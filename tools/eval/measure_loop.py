#!/usr/bin/env python3
# Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
# Author: Sorin Mihai Grigorescu
"""
Measures the loops of a sequence without ground truth, for check_eval.py's no-ground-truth mode: the relative pose between
frames that see the same place at least --min-gap seconds apart (the end of a sequence that comes back to its start, and
any revisit on the way), from the RGB-D images alone (no SLAM method is involved). Writes <sequence>/loop_anchors.json;
check_eval.py reports each method's error on these pairs as its loop drift.

Pairs: one frame every --step seconds; every two of them at least --min-gap seconds apart (at most a third of the
sequence) are tried. ORB features are matched i <-> j (ratio test, mutual best match). The matches with a valid depth in
i are back-projected and the pose of camera j is found by PnP + RANSAC, refined on the inliers (Levenberg-Marquardt);
then the same from j to i. A pair is kept when both directions have --min-inliers inliers and agree (T_ij * T_ji within
--max-cm and --max-deg of the identity); its pose is the mean of the two.
The pose is stored for the body frame B, the frame of the trajectories (the camera's Pose in datastream_1/calibration.cal
is T_B_C): T_Bi_Bj = T_B_C * T_Ci_Cj * T_C_B, the pose of B at t_j in B at t_i. The stamps are the camera's
timestamp_image_0, the clock of the trajectories.
No pair found: the sequence never comes back to a place it has seen; nothing is written. An existing loop_anchors.json
is kept (--force rewrites it).

Run it with the CyberCortex.AI venv (needs numpy, scipy, opencv, libconf):
    source /home/sorin/dev/src/CyberCortex.AI/venv/bin/activate
    python tools/eval/measure_loop.py /home/sorin/data/evaluation/cyc/robots
    python tools/eval/measure_loop.py /home/sorin/data/evaluation/cyc/robots --seqs 'wheeled*' --dry-run
"""

import argparse
import csv
import fnmatch
import json
import sys
import time
from pathlib import Path

try:
    import cv2
    import libconf
    import numpy as np
    from scipy.spatial.transform import Rotation
except ImportError as e:
    sys.exit(f"{e.name} not found: run with the venv, e.g. /home/sorin/dev/src/CyberCortex.AI/venv/bin/python " + " ".join(sys.argv))

ANCHORS_FILE = "loop_anchors.json"
ORB_FEATURES = 2000
RATIO = 0.8                         # Lowe's ratio test of the ORB matches
DEPTH_MAX_M = 6.0                   # depth used for back-projection, also capped by the calibration's range
DEPTH_SPREAD = 0.05                 # a keypoint's 3x3 depth patch varying more than this (relative): depth edge, not used


# ------------------------------------------------------------------------------------------------ sequence
class Camera:
    def __init__(self, cal_path):
        with open(cal_path) as f:
            c = libconf.load(f)
        s = c["LeftSensor"]
        self.size = (int(c["image_width"]), int(c["image_height"]))
        self.K = np.array([[s["focal_length_x"], 0.0, s["optical_center_x"]],
                           [0.0, s["focal_length_y"], s["optical_center_y"]],
                           [0.0, 0.0, 1.0]])
        self.dist = np.array([float(s.get(f"dist_coeff_{k}", 0.0)) for k in range(5)])
        pose = c.get("Pose", {})
        rot, tr = pose.get("Rotation", {}), pose.get("Translation", {})
        self.T_B_C = np.eye(4)                          # R = Rz * Ry * Rx, degrees
        self.T_B_C[:3, :3] = Rotation.from_euler("ZYX", [rot.get("z", 0.0), rot.get("y", 0.0), rot.get("x", 0.0)],
                                                 degrees=True).as_matrix()
        self.T_B_C[:3, 3] = [tr.get("x", 0.0), tr.get("y", 0.0), tr.get("z", 0.0)]
        rng = c.get("range", [0.3, DEPTH_MAX_M])
        self.z_min, self.z_max = float(rng[0]), min(float(rng[1]), DEPTH_MAX_M)


def read_frames(seq):
    """(timestamp_image_0 [s], rgb path, depth path) of every camera frame."""
    ds = seq / "datastream_1"
    with open(ds / "data_descriptor.csv", newline="") as f:
        rows = [r for r in csv.reader(f)][1:]
    return [(int(r[2]) / 1000.0, ds / r[3], ds / r[4]) for r in rows if len(r) >= 5]


def read_depth(path, size):
    """Depth [m] as float32: 16-bit PNG in millimetres, or 8-bit RGB in the CyC 24-bit encoding (metres * 1e5)."""
    d = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if d is None:
        return None
    if (d.shape[1], d.shape[0]) != size:              # nearest: no blending of no-depth pixels or encoded bytes
        d = cv2.resize(d, size, interpolation=cv2.INTER_NEAREST)
    if d.dtype == np.uint16:
        return d.astype(np.float32) * 1e-3
    if d.dtype == np.uint8 and d.ndim == 3:            # CDepthImageProcessing::image2depth (channels in OpenCV order)
        v = d[..., 0].astype(np.int32) | (d[..., 1].astype(np.int32) << 8) | (d[..., 2].astype(np.int32) << 16)
        return v.astype(np.float32) * 1e-5
    if d.dtype == np.float32:
        return d
    raise ValueError(f"{path}: unsupported depth image ({d.dtype}, {d.shape})")


class Frame:
    def __init__(self, t, rgb_path, depth_path, cam, orb):
        self.t = t
        gray = cv2.imread(str(rgb_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OSError(f"cannot read {rgb_path}")
        if (gray.shape[1], gray.shape[0]) != cam.size:
            gray = cv2.resize(gray, cam.size, interpolation=cv2.INTER_AREA)
        kps, self.des = orb.detectAndCompute(gray, None)
        self.uv = np.array([k.pt for k in kps], np.float64).reshape(-1, 2)
        self.xyz = backproject(self.uv, read_depth(depth_path, cam.size), cam)   # NaN where the depth is not usable


def backproject(uv, depth, cam):
    xyz = np.full((len(uv), 3), np.nan)
    if depth is None or len(uv) == 0:
        return xyz
    h, w = depth.shape
    x, y = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inside = (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)
    idx = np.flatnonzero(inside)
    patch = np.stack([depth[y[idx] + dy, x[idx] + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1)
    z = np.median(patch, 1)
    ok = (patch.min(1) > 0) & (patch.max(1) - patch.min(1) <= DEPTH_SPREAD * z) & (z >= cam.z_min) & (z <= cam.z_max)
    idx, z = idx[ok], z[ok]
    if len(idx):
        n = cv2.undistortPoints(uv[idx].reshape(-1, 1, 2), cam.K, cam.dist).reshape(-1, 2)
        xyz[idx] = np.c_[n * z[:, None], z]
    return xyz


# ------------------------------------------------------------------------------------------------ registration
def match(a, b, matcher, min_count):
    """Index pairs (ia, ib): ratio test a -> b, and b's best match back is a. Empty below min_count after the ratio test."""
    none = np.zeros((0, 2), int)
    if a.des is None or b.des is None or len(a.des) < 2 or len(b.des) < 2:
        return none
    pairs = [(m.queryIdx, m.trainIdx) for m, n in (k for k in matcher.knnMatch(a.des, b.des, k=2) if len(k) == 2)
             if m.distance < RATIO * n.distance]
    if len(pairs) < min_count:                         # most pairs of a sequence see different places: stop here
        return none
    back = {m.queryIdx: m.trainIdx for m in matcher.match(b.des, a.des)}
    return np.array([(i, j) for i, j in pairs if back.get(j) == i], int).reshape(-1, 2)


def pnp(xyz, uv, cam, args):
    """T (4x4) mapping the points' frame to the camera that sees them at uv, inliers, RMS reprojection error [px]."""
    ok = ~np.isnan(xyz[:, 0])
    xyz, uv = np.ascontiguousarray(xyz[ok]), np.ascontiguousarray(uv[ok])
    if len(xyz) < args.min_inliers:
        return None
    found, rvec, tvec, inl = cv2.solvePnPRansac(xyz, uv, cam.K, cam.dist, iterationsCount=1000,
                                                reprojectionError=args.ransac_px, confidence=0.9999,
                                                flags=cv2.SOLVEPNP_EPNP)
    if not found or inl is None or len(inl) < args.min_inliers:
        return None
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(xyz[inl], uv[inl], cam.K, cam.dist, rvec, tvec)
    proj = cv2.projectPoints(xyz[inl], rvec, tvec, cam.K, cam.dist)[0].reshape(-1, 2)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return T, len(inl), float(np.sqrt(((proj - uv[inl]) ** 2).sum(1).mean()))


def register(fi, fj, cam, matcher, args):
    """T_Ci_Cj from both directions, or None (too few inliers, or the two directions disagree)."""
    m = match(fi, fj, matcher, args.min_inliers)
    if len(m) < args.min_inliers:
        return None
    a = pnp(fi.xyz[m[:, 0]], fj.uv[m[:, 1]], cam, args)       # points of i seen by j: T_Cj_Ci
    b = pnp(fj.xyz[m[:, 1]], fi.uv[m[:, 0]], cam, args)       # points of j seen by i: T_Ci_Cj
    if a is None or b is None:
        return None
    Ta, Tb = np.linalg.inv(a[0]), b[0]
    D = np.linalg.inv(Ta) @ Tb
    gap_m, gap_deg = float(np.linalg.norm(D[:3, 3])), float(np.degrees(Rotation.from_matrix(D[:3, :3]).magnitude()))
    if gap_m * 100 > args.max_cm or gap_deg > args.max_deg:
        return None
    T = np.eye(4)
    T[:3, :3] = Rotation.from_matrix(np.stack([Ta[:3, :3], Tb[:3, :3]])).mean().as_matrix()
    T[:3, 3] = 0.5 * (Ta[:3, 3] + Tb[:3, 3])
    return T, (a[1], b[1]), (a[2], b[2]), gap_m, gap_deg


def pick(frames, step):
    """Frames at least step seconds apart."""
    out, last = [], -np.inf
    for f in frames:
        if f[0] - last >= step - 1e-6:
            out.append(f)
            last = f[0]
    return out


def measure(seq, args):
    cam = Camera(seq / "datastream_1" / "calibration.cal")
    frames = read_frames(seq)
    if len(frames) < 2:
        return None, "fewer than 2 camera frames"
    min_gap = min(args.min_gap, (frames[-1][0] - frames[0][0]) / 3.0)
    orb = cv2.ORB_create(ORB_FEATURES)
    sel = [Frame(*f, cam, orb) for f in pick(frames, args.step)]
    candidates = [(fi, fj) for k, fi in enumerate(sel) for fj in sel[k + 1:] if fj.t - fi.t >= min_gap]
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    T_C_B = np.linalg.inv(cam.T_B_C)
    pairs = []
    for fi, fj in candidates:
        r = register(fi, fj, cam, matcher, args)
        if r is None:
            continue
        T, inliers, reproj, gap_m, gap_deg = r
        T_B = cam.T_B_C @ T @ T_C_B
        pairs.append({"t_i": round(fi.t, 6), "t_j": round(fj.t, 6),
                      "t": [round(float(v), 5) for v in T_B[:3, 3]],
                      "q": [round(float(v), 7) for v in Rotation.from_matrix(T_B[:3, :3]).as_quat()],
                      "inliers": [int(v) for v in inliers], "reproj_px": [round(v, 2) for v in reproj],
                      "consistency_cm": round(gap_m * 100, 2), "consistency_deg": round(gap_deg, 3)})
    info = {"min_gap_s": round(min_gap, 3), "step_s": args.step, "frames": len(sel), "pairs_tried": len(candidates)}
    return (pairs, info), None


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_dir", type=Path, help="folder of sequences, e.g. /home/sorin/data/evaluation/cyc/robots")
    ap.add_argument("--seqs", help="comma list of sequence names or patterns (default: every sequence)")
    ap.add_argument("--min-gap", type=float, default=20.0,
                    help="least time between the two frames of a pair [s] (default 20, at most a third of the sequence)")
    ap.add_argument("--step", type=float, default=0.5, help="spacing of the frames tried [s] (default 0.5)")
    ap.add_argument("--min-inliers", type=int, default=40, help="PnP inliers needed in each direction (default 40)")
    ap.add_argument("--ransac-px", type=float, default=2.0, help="RANSAC reprojection threshold [px] (default 2)")
    ap.add_argument("--max-cm", type=float, default=3.0, help="largest disagreement of the two directions [cm] (default 3)")
    ap.add_argument("--max-deg", type=float, default=0.5, help="largest disagreement of the two directions [deg] (default 0.5)")
    ap.add_argument("--force", action="store_true", help=f"rewrite an existing {ANCHORS_FILE}")
    ap.add_argument("--dry-run", action="store_true", help="measure and print, write nothing")
    args = ap.parse_args()

    pats = [p.strip() for p in args.seqs.split(",")] if args.seqs else ["*"]
    seqs = [d for d in sorted(args.dataset_dir.iterdir())
            if (d / "datastream_1" / "data_descriptor.csv").exists() and any(fnmatch.fnmatch(d.name, p) for p in pats)]
    if not seqs:
        sys.exit(f"no sequence with a camera (datastream_1) in {args.dataset_dir}")
    for seq in seqs:
        out = seq / ANCHORS_FILE
        if out.exists() and not args.force and not args.dry_run:
            print(f"{seq.name}: {ANCHORS_FILE} exists, kept")
            continue
        t_start = time.time()
        res, why = measure(seq, args)
        if res is None:
            print(f"{seq.name}: skipped ({why})")
            continue
        pairs, info = res
        if not pairs:
            print(f"{seq.name}: no loop: none of the {info['pairs_tried']} frame pairs at least {info['min_gap_s']:.0f} s apart "
                  f"registers (the sequence never comes back to a place it has seen?); nothing written")
            continue
        inl = np.array([min(p["inliers"]) for p in pairs])
        gap = np.array([p["t_j"] - p["t_i"] for p in pairs])
        dist = np.array([np.linalg.norm(p["t"]) for p in pairs])
        cons = np.array([p["consistency_cm"] for p in pairs])
        t0 = min(p["t_i"] for p in pairs) - float(read_frames(seq)[0][0])
        print(f"{seq.name}: {len(pairs)}/{info['pairs_tried']} pairs ({time.time() - t_start:.0f} s); "
              f"{gap.min():.0f}-{gap.max():.0f} s apart, earliest frame at {t0:.1f} s; frames {dist.min():.2f}-{dist.max():.2f} m apart; "
              f"inliers median {np.median(inl):.0f} (min {inl.min()}); direction disagreement median {np.median(cons):.1f} cm")
        if args.dry_run:
            continue
        doc = {"sequence": seq.name,
               "pose": "T_Bi_Bj: pose of the body frame B at t_j in B at t_i (t: translation [m], q: quaternion xyzw); "
                       "t_i, t_j: camera timestamp_image_0 [s]",
               "method": "RGB-D registration: ORB matches, depth back-projection, PnP + RANSAC + LM in both directions "
                         "(measure_loop.py)",
               "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "params": {**info, "min_inliers": args.min_inliers, "ransac_px": args.ransac_px,
                          "max_cm": args.max_cm, "max_deg": args.max_deg}}
        # One pair per line: thousands of pairs on sequences that keep coming back
        body = json.dumps(doc, indent=1)[:-2] + ',\n "pairs": [\n' + ",\n".join("  " + json.dumps(p) for p in pairs) + "\n ]\n}\n"
        out.write_text(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
