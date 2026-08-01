#!/usr/bin/env python3
"""
eval_mesh_align_iou.py  (fast, stable; GT-referenced normalization)
-------------------------------------------------------------------
- Pre-rotate pred/gt (extrinsic XYZ in degrees)
- Normalize BOTH meshes by GT transform:
    * unit-sphere (radius = 1)  -> scale-match by radius
    * unit-diag   (diag   = 1)  -> scale-match by bbox diagonal
- Coarse Z init (±90, ±45, 180) on cached points (no re-sampling)
- Rigid ICP (point-to-point), strip any accidental scale from T
- Chamfer L2 and IoU (Open3D RaycastingScene SDF)
- IoU grid & GT SDF cached once; reused for yaw variants
- CSV logging

Columns:
timestamp,object,setup,name,cd_l2,iou,variant,normalize,vox_res,icp_iters,try_yaw180,pred,gt
"""
import argparse, csv, datetime, numpy as np, trimesh
from pathlib import Path
import open3d as o3d


# ----------------------- rotation helpers -----------------------
def parse_rot(s: str):
    """'x:90,y:180,z:0' -> (90,180,0)"""
    d = dict(x=0.0, y=0.0, z=0.0)
    if s:
        for kv in s.split(','):
            if ':' in kv:
                k, v = kv.split(':', 1)
                d[k.strip().lower()] = float(v)
    return d['x'], d['y'], d['z']

def euler_xyz_deg_to_T(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    """Extrinsic XYZ Euler (deg) -> 4x4 transform"""
    rx, ry, rz = np.radians([x, y, z])
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    R = (Rz @ Ry @ Rx).astype(np.float64)
    T = np.eye(4, dtype=np.float64); T[:3,:3] = R
    return T


# ----------------------- normalization -----------------------
def normalize_mesh_unit_sphere_r1(mesh: trimesh.Trimesh):
    """Center at centroid; scale so max radius = 1. Return (mesh_norm, T)."""
    m = mesh.copy()
    v = m.vertices
    center = v.mean(axis=0)
    v_centered = v - center
    R = np.max(np.linalg.norm(v_centered, axis=1))
    if R <= 0: R = 1.0
    v_norm = v_centered / R
    m.vertices = v_norm
    S = np.eye(4); S[:3,:3] *= (1.0/R)
    C = np.eye(4); C[:3,3] = -center
    T = S @ C
    return m, T

def normalize_mesh_unit_diag(mesh: trimesh.Trimesh):
    """Center at bbox center; scale so bbox diagonal = 1. Return (mesh_norm, T)."""
    m = mesh.copy()
    bmin, bmax = mesh.bounds
    center = (bmin + bmax) / 2.0
    diag = np.linalg.norm(bmax - bmin)
    if diag <= 0: diag = 1.0
    v = (m.vertices - center) / diag
    m.vertices = v
    S = np.eye(4); S[:3,:3] *= (1.0/diag)
    C = np.eye(4); C[:3,3] = -center
    T = S @ C
    return m, T

def max_radius(mesh: trimesh.Trimesh) -> float:
    v = np.asarray(mesh.vertices)
    return float(np.max(np.linalg.norm(v, axis=1)))

def bbox_diag(mesh: trimesh.Trimesh) -> float:
    bmin, bmax = mesh.bounds
    return float(np.linalg.norm(bmax - bmin))

def match_scale_by_radius(pred_n: trimesh.Trimesh, gt_n: trimesh.Trimesh):
    rp, rg = max_radius(pred_n), max_radius(gt_n)  # rg≈1 under sphere_r1
    if rp <= 0 or rg <= 0:
        return pred_n, 1.0
    s = rg / rp
    S = np.eye(4); S[:3,:3] *= s
    return apply_T(pred_n, S), s

def match_scale_by_bbox(pred_n: trimesh.Trimesh, gt_n: trimesh.Trimesh):
    dp, dg = bbox_diag(pred_n), bbox_diag(gt_n)    # dg≈1 under unit-diag
    if dp <= 0 or dg <= 0:
        return pred_n, 1.0
    s = dg / dp
    S = np.eye(4); S[:3,:3] *= s
    return apply_T(pred_n, S), s


# ----------------------- Open3D helpers -----------------------
def trimesh_to_o3d(mesh: trimesh.Trimesh):
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(mesh.vertices.astype(np.float64))
    m.triangles = o3d.utility.Vector3iVector(mesh.faces.astype(np.int32))
    try: m.compute_vertex_normals()
    except Exception: pass
    return m

def to_o3d_pcd(pts: np.ndarray):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    return pcd

def align_icp_rigid(Pp: np.ndarray, Pg: np.ndarray, iters: int = 300, thresh: float = 0.05):
    """Rigid ICP; we still strip scale below to be safe."""
    src = to_o3d_pcd(Pp)
    tgt = to_o3d_pcd(Pg)
    reg = o3d.pipelines.registration.registration_icp(
        src, tgt, thresh, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iters)
    )
    return reg.transformation  # 4x4

def strip_scale_from_T(T: np.ndarray):
    A = T[:3,:3]
    s = np.cbrt(max(1e-12, np.linalg.det(A)))
    R = A / s
    # project to SO(3) for stability
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    Tr = np.eye(4); Tr[:3,:3] = R; Tr[:3,3] = T[:3,3]
    return Tr, float(s)


# ----------------------- distances & IoU -----------------------
def sample_points(mesh: trimesh.Trimesh, n=100000):
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    return pts.astype(np.float32)

def rotate_pts_Z(pts: np.ndarray, deg: float) -> np.ndarray:
    rz = np.radians(deg)
    R = np.array([[np.cos(rz),-np.sin(rz),0],
                  [np.sin(rz), np.cos(rz),0],
                  [0,0,1]], dtype=np.float64)
    return (R @ pts.T).T.astype(np.float32)

def chamfer_l2(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.spatial import cKDTree
    ka = cKDTree(a); kb = cKDTree(b)
    da, _ = ka.query(b, k=1)
    db, _ = kb.query(a, k=1)
    return float((da**2).mean() + (db**2).mean())
def chamfer_l1(a,b):
    from scipy.spatial import cKDTree
    ka, kb = cKDTree(a), cKDTree(b)
    da,_ = ka.query(b, k=1)
    db,_ = kb.query(a, k=1)
    return float(da.mean() + db.mean())

def build_raycast_scene(mesh_tm: trimesh.Trimesh):
    leg = trimesh_to_o3d(mesh_tm)
    ten = o3d.t.geometry.TriangleMesh.from_legacy(leg)
    scene = o3d.t.geometry.RaycastingScene()
    _ = scene.add_triangles(ten)
    return scene

def compute_sdf(scene, pts: np.ndarray) -> np.ndarray:
    q = o3d.core.Tensor(pts.astype(np.float32))
    return scene.compute_signed_distance(q).numpy()

def make_iou_grid(pred: trimesh.Trimesh, gt: trimesh.Trimesh,
                  vox_res: int, eval_space: str, pad_vox: int):
    gmin, gmax = gt.bounds
    if eval_space == "union_bbox":
        pmin, pmax = pred.bounds
        bmin = np.minimum(gmin, pmin)
        bmax = np.maximum(gmax, pmax)
    else:
        bmin, bmax = gmin, gmax

    span = float((bmax - bmin).max())
    center = (bmin + bmax) * 0.5
    cube_min = center - span * 0.5
    pitch = span / float(vox_res)

    if pad_vox > 0:
        cube_min = cube_min - pitch * pad_vox
        span = span + 2.0 * pitch * pad_vox
        pitch = span / float(vox_res)

    axes = [np.linspace(0.5, vox_res - 0.5, vox_res, dtype=np.float32) * pitch + cube_min[i] for i in range(3)]
    X, Y, Z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    return pts, vox_res

def occ_from_scene(scene, pts: np.ndarray, vox_res: int):
    out = np.empty((pts.shape[0],), dtype=np.float32)
    BS = 400_000
    s = 0
    while s < pts.shape[0]:
        e = min(s + BS, pts.shape[0])
        out[s:e] = compute_sdf(scene, pts[s:e])
        s = e
    return (out <= 0.0).reshape(vox_res, vox_res, vox_res)

def iou_with_cached_grid_scenes(pred: trimesh.Trimesh, gt: trimesh.Trimesh,
                                vox_res=128, eval_space="gt_bbox", pad_vox=0):
    """Build grid once, build GT scene once, reuse both; return IoU and (grid, gt_scene, gt_occ)."""
    pts, N = make_iou_grid(pred, gt, vox_res, eval_space, pad_vox)
    gt_scene = build_raycast_scene(gt)
    gt_occ = occ_from_scene(gt_scene, pts, N)

    pred_scene = build_raycast_scene(pred)
    pred_occ = occ_from_scene(pred_scene, pts, N)

    inter = np.logical_and(pred_occ, gt_occ).sum()
    union = np.logical_or (pred_occ, gt_occ).sum()
    iou = float(inter / union) if union > 0 else 0.0
    return iou, (pts, N, gt_scene, gt_occ)

def iou_reuse_gt_cache(pred: trimesh.Trimesh, cache):
    pts, N, gt_scene, gt_occ = cache
    pred_scene = build_raycast_scene(pred)
    pred_occ = occ_from_scene(pred_scene, pts, N)
    inter = np.logical_and(pred_occ, gt_occ).sum()
    union = np.logical_or (pred_occ, gt_occ).sum()
    return float(inter / union) if union > 0 else 0.0


# ----------------------- utils -----------------------
def apply_T(mesh: trimesh.Trimesh, T: np.ndarray) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_transform(T)
    return m


def rotate_pts_axis(pts: np.ndarray, deg: float, axis: str) -> np.ndarray:
    a = axis.lower()
    r = np.radians(deg)
    if a == 'x':
        R = np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]], dtype=np.float64)
    elif a == 'y':
        R = np.array([[ np.cos(r),0, np.sin(r)],[0,1,0],[-np.sin(r),0, np.cos(r)]], dtype=np.float64)
    else:  # 'z'
        R = np.array([[ np.cos(r),-np.sin(r),0],[np.sin(r),np.cos(r),0],[0,0,1]], dtype=np.float64)
    return (R @ pts.T).T.astype(np.float32)

def T_rotX_mat(deg: float):
    r = np.radians(deg)
    R = np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]], dtype=np.float64)
    T = np.eye(4); T[:3,:3] = R; return T

def T_rotY_mat(deg: float):
    r = np.radians(deg)
    R = np.array([[ np.cos(r),0, np.sin(r)],[0,1,0],[-np.sin(r),0, np.cos(r)]], dtype=np.float64)
    T = np.eye(4); T[:3,:3] = R; return T

def T_rotZ_mat(deg: float) -> np.ndarray:
    rz = np.radians(deg)
    R = np.array([[ np.cos(rz), -np.sin(rz), 0],
                  [ np.sin(rz),  np.cos(rz), 0],
                  [ 0,           0,          1]])
    T = np.eye(4); T[:3,:3] = R
    return T
def T_yaw_180() -> np.ndarray:
    T = np.eye(4); T[0,0] = -1; T[1,1] = -1
    return T

def append_csv_row(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["timestamp","object","setup","name","cd_l1","cd_l2","iou","variant",
              "normalize","vox_res","icp_iters","try_yaw180","pred","gt"]
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if write_header: w.writeheader()
        w.writerow(row)


# ----------------------- main -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--object", default="")
    ap.add_argument("--setup",  default="")
    ap.add_argument("--name",   default="")
    ap.add_argument("--normalize", choices=["unit-sphere", "unit-diag"], default="unit-sphere")
    ap.add_argument("--vox_res", type=int, default=128)
    ap.add_argument("--pad_vox", type=int, default=6)
    ap.add_argument("--icp_iters", type=int, default=400)
    ap.add_argument("--try_yaw180", action="store_true")
    ap.add_argument("--csv_out", default="evaluation/expB/_dataset/metrics/mesh_eval_v1.csv")

    # pre-rotation, eval space, skip ICP
    ap.add_argument("--pre_rot_pred", type=str, default="x:0,y:0,z:0")
    ap.add_argument("--pre_rot_gt",   type=str, default="x:0,y:0,z:0")
    ap.add_argument("--eval_space", choices=["gt_bbox","union_bbox"], default="union_bbox")
    ap.add_argument("--no_icp", action="store_true")

    # speed knobs
    ap.add_argument("--coarse_pts", type=int, default=50000)
    ap.add_argument("--icp_pts",    type=int, default=70000)
    ap.add_argument("--z_cands",    type=str, default="0,180")
    ap.add_argument("--y_cands", type=str, default="0")
    ap.add_argument("--x_cands", type=str, default="-15,-10,-5,0,5,10,15")

    args = ap.parse_args()

    pred_path = Path(args.pred)
    gt_path   = Path(args.gt)
    if not args.name:
        args.name = pred_path.stem

    pred = trimesh.load(pred_path, force='mesh', process=False)
    gt   = trimesh.load(gt_path,   force='mesh', process=False)

    # 0) pre-rotations BEFORE normalization
    prx, pry, prz = parse_rot(args.pre_rot_pred)
    grx, gry, grz = parse_rot(args.pre_rot_gt)
    pred = apply_T(pred, euler_xyz_deg_to_T(prx, pry, prz))
    gt   = apply_T(gt,   euler_xyz_deg_to_T(grx, gry, grz))

    # 1) GT-referenced normalization
    if args.normalize == "unit-sphere":
        gt_n, Tg = normalize_mesh_unit_sphere_r1(gt)  # radius=1
        pred_n   = apply_T(pred, Tg)
        pred_n, s_match = match_scale_by_radius(pred_n, gt_n)
        print(f"[dbg] sphere: radius-match s = {s_match:.4f} | r_pred={max_radius(pred_n):.4f}, r_gt={max_radius(gt_n):.4f}")
    else:
        gt_n, Tg = normalize_mesh_unit_diag(gt)       # diag=1
        pred_n   = apply_T(pred, Tg)
        pred_n, s_match = match_scale_by_bbox(pred_n, gt_n)
        print(f"[dbg] diag:   bbox-match s = {s_match:.4f} | d_pred={bbox_diag(pred_n):.4f}, d_gt={bbox_diag(gt_n):.4f}")

    # 2) cache samples once
    Pp0 = sample_points(pred_n, args.coarse_pts)
    Pg0 = sample_points(gt_n,   args.coarse_pts)

    # 3) coarse Z init on cached points (rotate points, not meshes)
    z_list = [float(x) for x in args.z_cands.split(',') if x.strip()!='']
    y_list = [float(x) for x in args.y_cands.split(',') if x.strip()!='']
    x_list = [float(x) for x in args.x_cands.split(',') if x.strip()!='']

    best = (0.0, 0.0, 0.0)
    best_cd = float('inf')
    for z in z_list:
        Pz = rotate_pts_axis(Pp0, z, 'z')
        for y in y_list:
            Py = rotate_pts_axis(Pz, y, 'y')
            for x in x_list:
                Pzyx = rotate_pts_axis(Py, x, 'x')
                cd0 = chamfer_l2(Pzyx, Pg0)
                if cd0 < best_cd:
                    best_cd = cd0
                    best = (z, y, x)

    bz, by, bx = best
    print(f"[dbg] coarse ZYX: Z={bz}, Y={by}, X={bx} | cd0={best_cd:.6f}")

    # apply best ZYX to the mesh once before ICP
    T_coarse = T_rotZ_mat(bz) @ T_rotY_mat(by) @ T_rotX_mat(bx)
    pred_init = apply_T(pred_n, T_coarse)
    variant = f"zyx(z{int(bz)},y{int(by)},x{int(bx)})"

    # Rigid ICP (optional) -> always produce Ticp_rigid
    if getattr(args, "no_icp", False):
        Ticp_rigid = np.eye(4)  # no ICP, keep coarse pose
    else:
        Pp   = sample_points(pred_init, args.icp_pts)
        Pg   = sample_points(gt_n,     args.icp_pts)
        Ticp = align_icp_rigid(Pp, Pg, iters=args.icp_iters, thresh=0.05)
        Ticp_rigid, s_icp = strip_scale_from_T(Ticp)
        print(f"[dbg] ICP scale s = {s_icp:.4f} (should be ~1.0)")

    # Final aligned pred used for metrics
    pred_aligned = apply_T(pred_init, Ticp_rigid)

    # 5) metrics: Chamfer and IoU (cache GT grid/SDF once)
    Pp_a = sample_points(pred_aligned, args.icp_pts)
    Pg   = sample_points(gt_n,         args.icp_pts)
    cd_l2 = chamfer_l2(Pp_a, Pg)
    cd_l1 = chamfer_l1(Pp_a, Pg)


    iou0, cache = iou_with_cached_grid_scenes(
        pred_aligned, gt_n,
        vox_res=args.vox_res,
        eval_space=args.eval_space,
        pad_vox=args.pad_vox
    )
    best_iou = iou0

    if args.try_yaw180:
        pred_yaw = apply_T(pred_aligned, T_yaw_180())
        iou180 = iou_reuse_gt_cache(pred_yaw, cache)
        if iou180 > best_iou:
            best_iou, variant = iou180, "yawZ180"

    print(f"[RESULT] CD_L2={cd_l2:.6f}  IoU={best_iou:.4f}  variant={variant}")

    # CSV
    row = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "object": args.object,
        "setup":  args.setup,
        "name":   args.name,
        "cd_l1":  f"{cd_l1:.6f}",
        "cd_l2":  f"{cd_l2:.6f}",
        "iou":    f"{best_iou:.4f}",
        "variant": variant,
        "normalize": args.normalize,
        "vox_res": args.vox_res,
        "icp_iters": args.icp_iters,
        "try_yaw180": int(args.try_yaw180),
        "pred": str(pred_path),
        "gt":   str(gt_path),
    }
    append_csv_row(Path(args.csv_out), row)


if __name__ == "__main__":
    main()
