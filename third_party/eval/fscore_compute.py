"""F-score@τ additive geometry metric, using mev12's exact alignment.

Protocol (verbatim from adaptation-trainer/evaluation/iou.py):
  1. Load pred + gt (force='mesh', process=False)
  2. Optional per-object pre-rotation (from --pre_rot_pred / --pre_rot_gt, same as mev12)
  3. Normalize both to unit-diag (bbox diag = 1) using GT's transform + bbox scale match
  4. Coarse ZYX yaw search on 50k cached surface points, z∈{0,180}, y∈{0}, x∈{-15,..,15}
  5. Rigid ICP (Open3D point-to-point, iters=400, thresh=0.05), strip any scale
  6. Sample 70k points on final aligned pred and GT
  7. Compute F-score@τ (default τ=0.01 of unit-diag = 1% of bbox diagonal)

Rationale for τ=0.01 (unit-diag): standard convention in 3D reconstruction papers
(Dora, Wonder3D, LGM, MVDream evals) is 1% of bbox diagonal. Cross-paper
comparable. Fixed in advance and not tuned.

Usage:
  python fscore_compute.py --mev12_csv <csv>          # process every row
  python fscore_compute.py --pred X --gt Y --obj Z    # single pair
"""
import argparse, csv, os, sys, numpy as np, trimesh
from pathlib import Path
from scipy.spatial import cKDTree
import open3d as o3d

TAU = 0.01  # F-score threshold in unit-diag space (1% of bbox diagonal)

def apply_T(mesh, T):
    m = mesh.copy()
    v = np.asarray(m.vertices)
    m.vertices = (T[:3,:3] @ v.T).T + T[:3,3]
    return m

def euler_xyz_deg_to_T(x=0.0, y=0.0, z=0.0):
    rx, ry, rz = np.radians([x, y, z])
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    R = (Rz @ Ry @ Rx).astype(np.float64)
    T = np.eye(4); T[:3,:3] = R
    return T

def parse_rot(s):
    d = dict(x=0.0, y=0.0, z=0.0)
    if s:
        for kv in s.split(','):
            if ':' in kv:
                k, v = kv.split(':', 1)
                d[k.strip().lower()] = float(v)
    return d['x'], d['y'], d['z']

def normalize_unit_diag(mesh):
    m = mesh.copy()
    bmin, bmax = mesh.bounds
    center = (bmin + bmax) / 2.0
    diag = float(np.linalg.norm(bmax - bmin))
    if diag <= 0: diag = 1.0
    m.vertices = (m.vertices - center) / diag
    S = np.eye(4); S[:3,:3] *= (1.0/diag)
    C = np.eye(4); C[:3,3] = -center
    return m, S @ C

def bbox_diag(m):
    b0,b1 = m.bounds
    return float(np.linalg.norm(b1-b0))

def match_scale_by_bbox(pred_n, gt_n):
    dp, dg = bbox_diag(pred_n), bbox_diag(gt_n)
    if dp <= 0 or dg <= 0: return pred_n, 1.0
    s = dg / dp
    S = np.eye(4); S[:3,:3] *= s
    return apply_T(pred_n, S), s

def sample_points(mesh, n):
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    return pts.astype(np.float32)

def rot_axis_pts(pts, deg, axis):
    r = np.radians(deg); c, s = np.cos(r), np.sin(r)
    if axis == 'x':   R = np.array([[1,0,0],[0,c,-s],[0,s,c]])
    elif axis == 'y': R = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    else:             R = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    return (R @ pts.T).T.astype(np.float32)

def rot_axis_T(deg, axis):
    r = np.radians(deg); c, s = np.cos(r), np.sin(r)
    if axis == 'x':   R = np.array([[1,0,0],[0,c,-s],[0,s,c]])
    elif axis == 'y': R = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    else:             R = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    T = np.eye(4); T[:3,:3] = R
    return T

def chamfer_l2(a, b):
    ka = cKDTree(a); kb = cKDTree(b)
    da = ka.query(b)[0]; db = kb.query(a)[0]
    return float((da**2).mean() + (db**2).mean())

def icp(Pp, Pg, iters=400, thresh=0.05):
    src = o3d.geometry.PointCloud(); src.points = o3d.utility.Vector3dVector(Pp.astype(np.float64))
    tgt = o3d.geometry.PointCloud(); tgt.points = o3d.utility.Vector3dVector(Pg.astype(np.float64))
    reg = o3d.pipelines.registration.registration_icp(
        src, tgt, thresh, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iters))
    T = reg.transformation
    A = T[:3,:3]
    s = np.cbrt(max(1e-12, np.linalg.det(A)))
    R = A / s
    U, _, Vt = np.linalg.svd(R); R = U @ Vt
    Tr = np.eye(4); Tr[:3,:3] = R; Tr[:3,3] = T[:3,3]
    return Tr

def fscore(Pp, Pg, tau):
    ka = cKDTree(Pp); kg = cKDTree(Pg)
    d_p2g = kg.query(Pp)[0]  # each pred point to nearest gt
    d_g2p = ka.query(Pg)[0]  # each gt point to nearest pred
    prec = float((d_p2g < tau).mean())
    rec  = float((d_g2p < tau).mean())
    f = 2*prec*rec / (prec + rec + 1e-12)
    return f, prec, rec

def process_pair(pred_path, gt_path, pre_rot_pred="", pre_rot_gt="", n_coarse=50000, n_final=70000):
    pred = trimesh.load(pred_path, force='mesh', process=False)
    gt   = trimesh.load(gt_path,   force='mesh', process=False)
    # pre-rotate
    prx,pry,prz = parse_rot(pre_rot_pred); grx,gry,grz = parse_rot(pre_rot_gt)
    pred = apply_T(pred, euler_xyz_deg_to_T(prx,pry,prz))
    gt   = apply_T(gt,   euler_xyz_deg_to_T(grx,gry,grz))
    # unit-diag normalize using GT
    gt_n, Tg = normalize_unit_diag(gt)
    pred_n = apply_T(pred, Tg)
    pred_n, _ = match_scale_by_bbox(pred_n, gt_n)
    # coarse ZYX yaw
    Pp0 = sample_points(pred_n, n_coarse); Pg0 = sample_points(gt_n, n_coarse)
    best_cd, best = np.inf, (0.0,0.0,0.0)
    for z in [0.0, 180.0]:
        Pz = rot_axis_pts(Pp0, z, 'z')
        for y in [0.0]:
            Py = rot_axis_pts(Pz, y, 'y')
            for x in [-15.0,-10.0,-5.0,0.0,5.0,10.0,15.0]:
                Pzyx = rot_axis_pts(Py, x, 'x')
                cd = chamfer_l2(Pzyx, Pg0)
                if cd < best_cd: best_cd, best = cd, (z,y,x)
    bz,by,bx = best
    T_coarse = rot_axis_T(bz,'z') @ rot_axis_T(by,'y') @ rot_axis_T(bx,'x')
    pred_init = apply_T(pred_n, T_coarse)
    # ICP
    Pp = sample_points(pred_init, n_final); Pg = sample_points(gt_n, n_final)
    T_icp = icp(Pp, Pg)
    pred_aligned = apply_T(pred_init, T_icp)
    # Final sample + F-score
    Pp_a = sample_points(pred_aligned, n_final)
    Pg_a = sample_points(gt_n, n_final)
    f, p, r = fscore(Pp_a, Pg_a, TAU)
    cd = chamfer_l2(Pp_a, Pg_a)
    return dict(fscore=f, precision=p, recall=r, cd_l2=cd, variant=f"zyx(z{int(bz)},y{int(by)},x{int(bx)})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mev12_csv", type=str)
    ap.add_argument("--pred", type=str)
    ap.add_argument("--gt", type=str)
    ap.add_argument("--obj", type=str, default="single")
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--pre_rot_pred", type=str, default="")
    ap.add_argument("--pre_rot_gt", type=str, default="")
    ap.add_argument("--filter_setup", type=str, default="")
    args = ap.parse_args()

    rows = []
    if args.mev12_csv:
        with open(args.mev12_csv) as f:
            rdr = csv.DictReader(f)
            for r in rdr:
                if args.filter_setup and r.get("setup","") != args.filter_setup: continue
                if r.get("normalize") != "unit-diag": continue
                rows.append({
                    "obj": r["object"],
                    "pred": r["pred"],
                    "gt": r["gt"],
                    "setup": r.get("setup",""),
                    "pre_rot_pred": args.pre_rot_pred,
                    "pre_rot_gt": args.pre_rot_gt,
                })
    else:
        rows.append({"obj": args.obj, "pred": args.pred, "gt": args.gt, "setup":"single",
                     "pre_rot_pred": args.pre_rot_pred, "pre_rot_gt": args.pre_rot_gt})

    out = []
    for r in rows:
        try:
            m = process_pair(r["pred"], r["gt"], r["pre_rot_pred"], r["pre_rot_gt"])
            m["obj"] = r["obj"]; m["setup"] = r["setup"]; m["pred"] = r["pred"]; m["gt"] = r["gt"]
            out.append(m)
            print(f"{r['setup']:>30}  {r['obj']:<20}  F={m['fscore']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}  CD={m['cd_l2']:.6f}")
        except Exception as e:
            print(f"FAIL {r['obj']}: {e}", file=sys.stderr)

    if out:
        fields = ["obj","setup","fscore","precision","recall","cd_l2","variant","pred","gt"]
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for r in out:
                w.writerow({k: r.get(k,"") for k in fields})
        fs = [r["fscore"] for r in out]
        print(f"\nWROTE {args.out_csv}  n={len(out)}  mean_F@{TAU}={np.mean(fs):.4f}")

if __name__ == "__main__":
    main()
