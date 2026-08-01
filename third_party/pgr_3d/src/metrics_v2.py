"""
metrics_v2.py — adaptation-trainer-aligned evaluation for PGR-3D.

Implements the full adaptation-trainer recipe from:
  adaptation-trainer/evaluation/iou.py  +  00.IMPORTANT_runadaptation-trainer_mesh_B_plus_2.sh

Key differences from metrics_v1 (metrics.py):
  * GT-referenced normalization (not independent per-mesh)
  * Pre-rotation before comparison (pred X:+90, GT X:0 Z:per-object)
  * Coarse Z+X rotation search + rigid ICP (400 iters, 70K pts)
  * Open3D RaycastingScene SDF for IoU at 256³ (not trimesh 64³)
  * Both unit-sphere AND unit-diag normalizations, reported separately
  * NVS: alpha-composite on white background (same as adaptation-trainer eval_nvs.py)

Returns keys: cd_l2_sphere, cd_l2_diag, iou_sphere, iou_diag, psnr, ssim, lpips
"""
from __future__ import annotations

import logging
import numpy as np
import random
from pathlib import Path
from typing import Optional

import torch
import trimesh
import open3d as o3d

# Phase 2.4 reproducibility — pin RNG before sampling for CD/IoU.
# Affects: trimesh.sample.sample_surface (uses NumPy's global RNG),
# any other library that touches Python's `random`, and torch where used.
np.random.seed(0)
random.seed(0)
torch.manual_seed(0)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(0)
from scipy.spatial import cKDTree

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-object GT Z-rotation (degrees). Formula: 90 - adaptation-trainer_base_angle.
# Source: adaptation-trainer/00.IMPORTANT_runadaptation-trainer_mesh_B_plus_2.sh  get_angle_deg()
# ---------------------------------------------------------------------------
_GT_ROT_Z: dict[str, float] = {
    # base_angle = 270  →  90 - 270 = -180
    "alarm": -180.0, "backpack": -180.0, "blocks": -180.0, "chicken": -180.0,
    "grandfather": -180.0, "grandmother": -180.0, "lion": -180.0,
    "lunch_bag": -180.0, "mario": -180.0, "oil": -180.0,
    "soap": -180.0, "sofa": -180.0,
    # base_angle = 225  →  90 - 225 = -135
    "school_bus2": -135.0, "shoe": -135.0, "train": -135.0, "turtle": -135.0,
    # base_angle = 180  →  90 - 180 = -90
    "elephant": -90.0, "school_bus1": -90.0,
    # base_angle = 112.5  →  90 - 112.5 = -22.5
    "sorter": -22.5,
    # base_angle = 0  →  90 - 0 = +90  (default for all others)
}
_GT_ROT_Z_DEFAULT = 90.0


# ---------------------------------------------------------------------------
# OmniObject3D entries.
#
# The GSO values above are that object's canonical front azimuth, taken from
# adaptation-trainer get_angle_deg() as rot_z = 90 - base_angle, and they are the SAME numbers
# render_gso30_eval_novelviews.py renders the GT with. That equality is the actual
# protocol rule: the azimuth used to pre-rotate GT for the metric must match the
# azimuth the GT was rendered at.
#
# OmniObject3D GT is rendered at rotate_z = 0.0 for every object
# (scripts/render_omni_eval.py), so parity requires 0.0 here. Without these
# entries Omni objects silently inherit the +90 default, which is NOT a spin but
# a TIP -- Omni scans are Y-up, so a Z-rotation lays them over -- and the coarse
# search (z in {0,180}, x in +-15 deg) cannot undo 90 deg. Measured on vase_001:
# CD 0.266 with the +90 default vs 0.013 at 0.0, deterministic (repeat spread ~4%).
#
# Set from configs/omni30_objects.txt. GSO behaviour is untouched.
# ---------------------------------------------------------------------------
_GT_ROT_Z.update({o: 0.0 for o in [
    "bottle_030",
    "bowl_001",
    "cup_001",
    "dish_001",
    "vase_001",
    "kettle_001",
    "teapot_001",
    "flower_pot_001",
    "glasses_case_001",
    "wallet_001",
    "dice_001",
    "rubik_cube_001",
    "toy_car_001",
    "toy_train_001",
    "toy_bus_001",
    "toy_plane_001",
    "dinosaur_001",
    "frisbee_002",
    "apple_001",
    "banana_001",
    "hamburger_001",
    "donut_001",
    "corn_001",
    "bread_001",
    "cake_001",
    "hammer_004",
    "scissor_002",
    "calculator_001",
    "mouse_002",
    "remote_control_004",
]})



def gt_rot_z(object_name: str) -> float:
    return _GT_ROT_Z.get(object_name, _GT_ROT_Z_DEFAULT)


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------

def _Rx(deg: float) -> np.ndarray:
    r = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])


def _Ry(deg: float) -> np.ndarray:
    r = np.radians(deg)
    return np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])


def _Rz(deg: float) -> np.ndarray:
    r = np.radians(deg)
    return np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])


def _T4(R: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    return T


def _apply_T(mesh: trimesh.Trimesh, T: np.ndarray) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_transform(T)
    return m


# ---------------------------------------------------------------------------
# GT-referenced normalization
# ---------------------------------------------------------------------------

def _normalize_unit_sphere(mesh: trimesh.Trimesh):
    """Center at vertex centroid; scale so max-radius = 1. Returns (mesh_norm, T4x4)."""
    m = mesh.copy()
    center = m.vertices.mean(axis=0)
    v = m.vertices - center
    R = float(np.max(np.linalg.norm(v, axis=1)))
    if R <= 0:
        R = 1.0
    m.vertices = v / R
    S = np.eye(4); S[:3, :3] *= (1.0 / R)
    C = np.eye(4); C[:3, 3] = -center
    return m, S @ C


def _normalize_unit_diag(mesh: trimesh.Trimesh):
    """Center at bbox center; scale so bbox diagonal = 1. Returns (mesh_norm, T4x4)."""
    m = mesh.copy()
    bmin, bmax = mesh.bounds
    center = (bmin + bmax) / 2.0
    diag = float(np.linalg.norm(bmax - bmin))
    if diag <= 0:
        diag = 1.0
    m.vertices = (m.vertices - center) / diag
    S = np.eye(4); S[:3, :3] *= (1.0 / diag)
    C = np.eye(4); C[:3, 3] = -center
    return m, S @ C


def _max_radius(mesh: trimesh.Trimesh) -> float:
    return float(np.max(np.linalg.norm(mesh.vertices, axis=1)))


def _bbox_diag(mesh: trimesh.Trimesh) -> float:
    bmin, bmax = mesh.bounds
    return float(np.linalg.norm(bmax - bmin))


def _match_scale(pred_n: trimesh.Trimesh, gt_n: trimesh.Trimesh, mode: str):
    """Scale pred to match GT's radius (sphere) or bbox diag (diag)."""
    if mode == "unit-sphere":
        rp, rg = _max_radius(pred_n), _max_radius(gt_n)
        s = rg / max(rp, 1e-12)
    else:
        dp, dg = _bbox_diag(pred_n), _bbox_diag(gt_n)
        s = dg / max(dp, 1e-12)
    S = np.eye(4); S[:3, :3] *= s
    return _apply_T(pred_n, S)


# ---------------------------------------------------------------------------
# Sampling + coarse search + ICP
# ---------------------------------------------------------------------------

def _sample(mesh: trimesh.Trimesh, n: int) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    return pts.astype(np.float32)


def _rotate_pts(pts: np.ndarray, R: np.ndarray) -> np.ndarray:
    return (R @ pts.T).T.astype(np.float32)


def _cd_l2(a: np.ndarray, b: np.ndarray) -> float:
    ka, kb = cKDTree(a), cKDTree(b)
    da, _ = ka.query(b, k=1)
    db, _ = kb.query(a, k=1)
    return float((da ** 2).mean() + (db ** 2).mean())


def _to_o3d_pcd(pts: np.ndarray):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    return pcd


def _icp_rigid(Pp: np.ndarray, Pg: np.ndarray, iters: int = 400, thresh: float = 0.05):
    """Rigid point-to-point ICP. Returns 4×4 transform."""
    src = _to_o3d_pcd(Pp)
    tgt = _to_o3d_pcd(Pg)
    reg = o3d.pipelines.registration.registration_icp(
        src, tgt, thresh, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iters),
    )
    return reg.transformation


def _strip_scale(T: np.ndarray):
    """Strip any scale from a 4×4 transform, project rotation to SO(3)."""
    A = T[:3, :3]
    s = float(np.cbrt(max(1e-12, np.linalg.det(A))))
    U, _, Vt = np.linalg.svd(A / s)
    R_clean = U @ Vt
    Tr = np.eye(4, dtype=np.float64)
    Tr[:3, :3] = R_clean
    Tr[:3, 3] = T[:3, 3]
    return Tr


def _align_mesh(pred_n: trimesh.Trimesh, gt_n: trimesh.Trimesh,
                coarse_pts: int = 50_000, icp_pts: int = 70_000,
                icp_iters: int = 400,
                z_cands: list[float] | None = None,
                x_cands: list[float] | None = None) -> trimesh.Trimesh:
    """
    Coarse Z+X rotation search → ICP → return aligned pred mesh.

    Matches adaptation-trainer iou.py:
      z_cands = [0, 180]  (only two coarse Z candidates)
      x_cands = [-15, -10, -5, 0, 5, 10, 15]  (±15° tilt search)
    """
    if z_cands is None:
        z_cands = [0.0, 180.0]
    if x_cands is None:
        x_cands = [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0]

    Pp0 = _sample(pred_n, coarse_pts)
    Pg0 = _sample(gt_n, coarse_pts)

    best_cd = float("inf")
    best_z, best_x = 0.0, 0.0
    for z in z_cands:
        Pz = _rotate_pts(Pp0, _Rz(z))
        for x in x_cands:
            Pzx = _rotate_pts(Pz, _Rx(x))
            cd = _cd_l2(Pzx, Pg0)
            if cd < best_cd:
                best_cd = cd
                best_z, best_x = z, x

    T_coarse = _T4(_Rz(best_z) @ _Rx(best_x))
    pred_init = _apply_T(pred_n, T_coarse)

    Pp = _sample(pred_init, icp_pts)
    Pg = _sample(gt_n, icp_pts)
    T_icp = _icp_rigid(Pp, Pg, iters=icp_iters)
    T_icp = _strip_scale(T_icp)

    return _apply_T(pred_init, T_icp)


def _align_mesh_robust(pred_n: trimesh.Trimesh, gt_n: trimesh.Trimesh,
                       coarse_pts: int = 50_000, icp_pts: int = 70_000,
                       icp_iters: int = 400,
                       z_cands: list[float] | None = None,
                       x_cands: list[float] | None = None) -> trimesh.Trimesh:
    """Omni v3 (symmetry-robust) alignment. Differs from _align_mesh in ONE way:
    it ICP-refines EVERY (z,x) candidate and returns the one with the lowest FINAL
    (post-ICP) CD -- an approximation of min over the object's symmetry orbit -- instead
    of picking a single coarse winner by coarse CD and refining only that. A dense yaw
    grid is used so a rotationally-symmetric object's true basin is always among the
    candidates. Determinism comes from the caller seeding the RNG per object.
    NOTE: this path is NEVER used for GSO (evaluate_object_v2 default is _align_mesh)."""
    if z_cands is None:
        z_cands = [float(z) for z in range(0, 360, 45)]      # 8 yaws (45deg)
    if x_cands is None:
        x_cands = [0.0]   # ICP recovers small tilt from each yaw init

    # A3 (v4 hardening): SUPERSET-MIN. Candidate coarse orientations = the yaw grid about the
    # (canonicalised) up-axis PLUS the 6 axis-aligned face orientations (identity, +-90 about X
    # and Y, 180 about X). ICP-refine EVERY candidate, report the min post-ICP CD. Adding
    # candidates is monotonically safe: aligned CD is a min over the transform class, so an extra
    # candidate can only lower the reported CD, never raise it. The face orientations make the
    # search robust to any residual up-axis error even if canonicalisation is imperfect.
    face_R = [np.eye(3), _Rx(90.0), _Rx(-90.0), _Ry(90.0), _Ry(-90.0), _Rx(180.0)]
    coarse = [_Rz(z) @ _Rx(x) for z in z_cands for x in x_cands] + face_R
    Pg_icp = _sample(gt_n, icp_pts)
    best_cd = float("inf"); best_mesh = None
    for R in coarse:
        pred_init = _apply_T(pred_n, _T4(R))
        T_icp = _strip_scale(_icp_rigid(_sample(pred_init, icp_pts), Pg_icp, iters=icp_iters))
        cand = _apply_T(pred_init, T_icp)
        cd = _cd_l2(_sample(cand, icp_pts), Pg_icp)
        if cd < best_cd:
            best_cd = cd; best_mesh = cand
    return best_mesh


# ---------------------------------------------------------------------------
# CD-L2
# ---------------------------------------------------------------------------

def _compute_cd_l2(pred_aligned: trimesh.Trimesh, gt_n: trimesh.Trimesh,
                   n_pts: int = 70_000) -> float:
    Pp = _sample(pred_aligned, n_pts)
    Pg = _sample(gt_n, n_pts)
    return _cd_l2(Pp, Pg)


# ---------------------------------------------------------------------------
# IoU via Open3D RaycastingScene SDF
# ---------------------------------------------------------------------------

def _trimesh_to_o3d_mesh(mesh: trimesh.Trimesh):
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(mesh.vertices.astype(np.float64))
    m.triangles = o3d.utility.Vector3iVector(mesh.faces.astype(np.int32))
    return m


def _build_raycast_scene(mesh: trimesh.Trimesh):
    leg = _trimesh_to_o3d_mesh(mesh)
    ten = o3d.t.geometry.TriangleMesh.from_legacy(leg)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(ten)
    return scene


def _occ_from_scene(scene, pts: np.ndarray, vox_res: int, batch: int = 400_000) -> np.ndarray:
    out = np.empty(pts.shape[0], dtype=np.float32)
    for s in range(0, pts.shape[0], batch):
        e = min(s + batch, pts.shape[0])
        q = o3d.core.Tensor(pts[s:e].astype(np.float32))
        out[s:e] = scene.compute_signed_distance(q).numpy()
    return (out <= 0.0).reshape(vox_res, vox_res, vox_res)


def _compute_iou(pred_aligned: trimesh.Trimesh, gt_n: trimesh.Trimesh,
                 vox_res: int = 256) -> float:
    """IoU in gt_bbox eval space (matches adaptation-trainer iou.py --eval_space gt_bbox --pad_vox 0)."""
    gmin, gmax = gt_n.bounds
    span = float((gmax - gmin).max())
    center = (gmin + gmax) * 0.5
    pitch = span / float(vox_res)

    axes = [
        np.linspace(0.5, vox_res - 0.5, vox_res, dtype=np.float32) * pitch + center[i] - span * 0.5
        for i in range(3)
    ]
    X, Y, Z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    gt_scene = _build_raycast_scene(gt_n)
    pr_scene = _build_raycast_scene(pred_aligned)

    gt_occ = _occ_from_scene(gt_scene, pts, vox_res)
    pr_occ = _occ_from_scene(pr_scene, pts, vox_res)

    inter = np.logical_and(pr_occ, gt_occ).sum()
    union = np.logical_or(pr_occ, gt_occ).sum()
    return float(inter / union) if union > 0 else 0.0


# ---------------------------------------------------------------------------
# NVS metrics (unchanged from v1 — alpha-composite on white, same as adaptation-trainer)
# ---------------------------------------------------------------------------

def _load_rgb_white(path: str) -> np.ndarray:
    """Load PNG, alpha-composite on white background → float32 [0,1] HxWx3."""
    from PIL import Image
    img = Image.open(path)
    arr = np.array(img).astype(np.float32) / 255.0
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb, alpha = arr[:, :, :3], arr[:, :, 3:4]
        arr = rgb * alpha + (1.0 - alpha)   # composite on white
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pass
    else:
        arr = arr[:, :, :3]
    return arr.clip(0, 1)


def _psnr_ssim_lpips(gt_paths: list[str], pred_paths: list[str]) -> dict:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    import lpips as lpips_lib
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips_lib.LPIPS(net="vgg").to(device).eval()

    psnrs, ssims, lps = [], [], []
    for gp, pp in zip(gt_paths, pred_paths):
        g = _load_rgb_white(gp)    # [0,1] float
        p = _load_rgb_white(pp)
        g8 = (g * 255).clip(0, 255).astype(np.uint8)
        p8 = (p * 255).clip(0, 255).astype(np.uint8)
        psnrs.append(peak_signal_noise_ratio(g8, p8, data_range=255))
        ssims.append(structural_similarity(g8, p8, data_range=255, channel_axis=-1))

        with torch.no_grad():
            gt_t = torch.from_numpy(g).permute(2, 0, 1).unsqueeze(0).to(device)
            pr_t = torch.from_numpy(p).permute(2, 0, 1).unsqueeze(0).to(device)
            lps.append(float(lpips_fn(gt_t * 2 - 1, pr_t * 2 - 1).flatten()[0].cpu()))

    return {"psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)), "lpips": float(np.mean(lps))}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_object_v2(
    gt_mesh_path: str,
    pred_mesh_path: str,
    gt_images: list[str],
    pred_images: list[str],
    object_name: str,
    icp_iters: int = 400,
    vox_res: int = 256,
    n_pts: int = 70_000,
    verbose: bool = False,
    normalization: str = "sphere",
    symmetry_robust: bool = False,
) -> dict:
    """
    Full adaptation-trainer-aligned evaluation for one object.

    normalization: "sphere" | "diag" | "both"
      sphere → returns cd_l2_sphere, iou_sphere, psnr, ssim, lpips
      diag   → returns cd_l2_diag,   iou_diag,   psnr, ssim, lpips
      both   → all six geometry keys + psnr, ssim, lpips
    """
    gt_path   = Path(gt_mesh_path)
    pred_path = Path(pred_mesh_path)

    if not gt_path.exists():
        raise FileNotFoundError(f"GT mesh not found: {gt_path}")
    if not pred_path.exists():
        raise FileNotFoundError(f"Pred mesh not found: {pred_path}")

    if symmetry_robust:
        # Omni v3: deterministic per-object seed => identical inputs give identical floats
        # regardless of call order (kills the RNG-order lottery documented in
        # omni_dataset_info.md). GSO path (symmetry_robust=False) is untouched.
        import hashlib as _hl
        _sd = int(_hl.md5(object_name.encode()).hexdigest()[:8], 16)
        np.random.seed(_sd); random.seed(_sd); torch.manual_seed(_sd)

    gt   = trimesh.load(str(gt_path),   force="mesh", process=False)
    pred = trimesh.load(str(pred_path), force="mesh", process=False)

    # Pre-rotation: pred X:+90, GT X:0, Z:per-object
    pred_pre = _T4(_Rx(90.0))
    gt_z     = gt_rot_z(object_name)
    gt_pre   = _T4(_Rz(gt_z))

    pred = _apply_T(pred, pred_pre)
    gt   = _apply_T(gt,   gt_pre)

    # A2 (Omni v4 CANONICALISATION): OmniObject3D GT is Y-up (raw_scans), but pred receives
    # X:+90 above and lands Z-up. The v3 aligner yaw-searches about Z only, so it cannot rotate
    # the GT's Y-up onto the pred's Z-up (a 90 deg X mismatch) and ICP bridged it inconsistently
    # (kettle over-reported 7x, vase 2x vs an independent referee). Bring the Omni GT to the SAME
    # Z-up as pred with one deterministic X:+90, so the yaw+ICP search operates on a matched
    # up-axis. Verified to recover the referee CD to 3 dp on kettle/vase/toy_car/bottle.
    # GSO path (symmetry_robust=False) is byte-identical: this rotation is NOT applied there.
    if symmetry_robust:
        gt = _apply_T(gt, _T4(_Rx(90.0)))

    results: dict = {}

    _modes = []
    if normalization in ("sphere", "both"):
        _modes.append("unit-sphere")
    if normalization in ("diag", "both"):
        _modes.append("unit-diag")

    for mode in _modes:
        tag = "sphere" if mode == "unit-sphere" else "diag"

        if mode == "unit-sphere":
            gt_n, Tg = _normalize_unit_sphere(gt)
        else:
            gt_n, Tg = _normalize_unit_diag(gt)

        if symmetry_robust:
            # Omni v3 fix: normalize pred INDEPENDENTLY to unit-sphere (own centroid, own
            # max-radius), so it is the same size as gt_n and ICP only needs pose. The legacy
            # path below applies GT's transform to pred then _match_scale, but _max_radius is
            # measured from the ORIGIN while pred is off-centre after Tg -> the offset inflates
            # pred's radius and _match_scale shrinks pred (severe when pred/GT centroids differ,
            # as for OmniObject3D full-scan GT vs Wonder3D mesh). GSO path unchanged.
            if mode == "unit-sphere":
                pred_n, _ = _normalize_unit_sphere(pred)
            else:
                pred_n, _ = _normalize_unit_diag(pred)
        else:
            pred_n = _apply_T(pred, Tg)
            pred_n = _match_scale(pred_n, gt_n, mode)

        if verbose:
            print(f"  [{tag}] Aligning pred …")

        pred_aligned = (_align_mesh_robust if symmetry_robust else _align_mesh)(
            pred_n, gt_n, icp_iters=icp_iters)

        cd = _compute_cd_l2(pred_aligned, gt_n, n_pts=n_pts)
        iou = _compute_iou(pred_aligned, gt_n, vox_res=vox_res)

        if verbose:
            print(f"  [{tag}] CD-L2={cd:.6f}  IoU={iou:.4f}")

        results[f"cd_l2_{tag}"]  = cd
        results[f"iou_{tag}"]    = iou

    # NVS metrics
    try:
        nvs = _psnr_ssim_lpips(gt_images, pred_images)
        results.update(nvs)
    except Exception as exc:
        LOGGER.warning("NVS metrics failed: %s", exc)
        results.update({"psnr": float("nan"), "ssim": float("nan"), "lpips": float("nan")})

    return results


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys, time

    GT_MESH   = "<GSO_GT_MESH_ROOT>/mario/meshes/model.obj"
    PRED_MESH = "<YOUR_PRED_DIR>/mario/mesh.obj"
    GT_NV     = "<GSO_GT_NVS_ROOT>/mario"
    PRED_NV   = "<YOUR_PRED_DIR>/mario"

    gt_views   = [f"{GT_NV}/view_{i:02d}.png"   for i in range(16)]
    pred_views = [f"{PRED_NV}/view_{i:02d}.png" for i in range(16)]

    missing_gt   = [p for p in gt_views   if not Path(p).exists()]
    missing_pred = [p for p in pred_views if not Path(p).exists()]
    if missing_gt or missing_pred:
        print(f"Missing GT views: {len(missing_gt)}, pred views: {len(missing_pred)}")
        print("Running mesh-only test (no NVS).")
        gt_views = pred_views = []

    print("=== metrics_v2 smoke test: mario baseline ===")
    t0 = time.perf_counter()
    m = evaluate_object_v2(
        GT_MESH, PRED_MESH,
        gt_views, pred_views,
        object_name="mario",
        vox_res=256,
        n_pts=70_000,
        verbose=True,
    )
    elapsed = time.perf_counter() - t0

    print(f"\n--- Results ({elapsed:.1f}s) ---")
    for k, v in m.items():
        print(f"  {k:20s}: {v:.6f}")

    print("\n--- v1 reference (no alignment) ---")
    print("  cd (v1):   0.1138  (target v2: ~0.02-0.05)")
    print("  iou (v1):  0.0036  (target v2: ~0.40-0.65)")
