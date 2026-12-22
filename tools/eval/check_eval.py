#!/usr/bin/env python3
# Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
# Author: Sorin Mihai Grigorescu
"""
Evaluates the trajectories written by run_eval.py against the ground truth and prints one table per sequence
(ThreadSLAM and every baseline), plus a summary over the sequences when there are several.

Reads <out>/<dataset>/<method>_trajectory_<sequence>.txt, <method>_timing_<sequence>.csv and runs/<method>_<sequence>.json
(default <out>: logs/eval), and the ground truth of each sequence in --data. Nothing is run or written (except --csv).

Metrics (as in the datasets' README, evo-like):
    ATE      absolute trajectory error after a least-squares alignment of the positions (SE(3), no scale; --align sim3)
    rot      rotation error after the same alignment
    RPE      relative error over --delta metres of ground-truth path, all pairs (translation [cm], rotation [deg])
    scale    the Sim(3) alignment's scale: far from 1 means a wrong metric scale or a diverged run (flagged with !)
    cover    share of the ground-truth time with estimated poses (an estimate gap > 1 s counts as not covered)
Rankings count failures: on each sequence the completed runs rank by ATE RMSE, and the failures share the last places.
A failure is a run that did not finish (crash, exit code, timeout, interrupted, no poses, not run), has no pose inside
the ground truth, or covers less than MIN_COVER of the ground-truth time. The summary ranks the methods by their mean rank.
Ground truth per dataset:
    TUM RGB-D, VCU-RVI   groundtruth_body.txt: pose of the CyC body frame B, compared with the published pose of B
    ROVER                position of the total-station prism: the estimate is moved to the prism
                         (t_W_B + R_W_B * gt_point_in_body_m), translation only, RPE in the world frame
The poses are compared at the timestamps of the sparser stream, the denser one interpolated (linear + slerp) where its
samples are at most --max-gap apart: mocap dropouts and the corridors outside the mocap volume are left out.

No-ground-truth mode, for the sequences without one (sequence.json "ground_truth": null, e.g. the CyC robot recordings):
    drift    error of the estimated relative pose T_W_Bi^-1 * T_W_Bj on the frame pairs of the sequence's loop_anchors.json
             (measure_loop.py: frames at least 20 s apart that see the same place, registered from their RGB-D images),
             median over the pairs that all the completed runs of the sequence cover, so that they compare like for like
             (translation [cm], rotation [deg]); the numbers depend on the runs selected (--methods). Loop closure hides
             drift: run a method with its loop closure off to measure the drift of its odometry
    path     path length, from poses 1 s apart (walking sway and jitter left out). Off the median path of the methods by
             more than PATH_RATIO either way, the run counts as a failure: a stalled estimate barely moves and scores a
             small loop drift. The median of the completed runs of every method with a result on the sequence, one per
             method (the <method>_LC ones left out), whatever --methods selects, when there are at least PATH_MIN_RUNS
             of them: a run fails the check alike in every table
    v p90    90th percentile of the speed over 1 s: above the sequence's max speed (sequence.json "max_speed_mps",
             --max-speed, default MAX_SPEED_MPS), the run has diverged
    plane    RMS distance of the positions from their best-fit plane; tilt: RMS change of the body's attitude to that plane.
             Flagged with ! above PLANE_FLAG_M on a sequence on a flat floor (sequence.json "planar": true, or --planar)
    cover    share of the recording's camera time with estimated poses, on the camera's clock with the recording's own gaps
             (camera frames more than 1 s apart) cut out: an estimate gap longer than 1 s there counts as not covered
The runs rank by drift. The failures are as above, plus a diverged run, a run with its path off the median and a run with
no pose at any loop pair. Without loop_anchors.json (not measured, or the sequence never comes back) the completed runs
share the places.

Run it with the CyberCortex.AI venv (needs numpy, scipy):
    source /home/sorin/dev/src/CyberCortex.AI/venv/bin/activate
    python tools/eval/check_eval.py                                  # lists the datasets with results
    python tools/eval/check_eval.py vcu_rvi --seqs lab-simple1       # table of one sequence
    python tools/eval/check_eval.py vcu_rvi --seqs 'lab-simple*'     # tables + summary of the lab-simple sequences
    python tools/eval/check_eval.py vcu_rvi --scan-offset            # + best camera / ground-truth time offset
    python tools/eval/check_eval.py all --csv logs/eval/eval.csv     # every dataset, metrics also written as CSV
    python tools/eval/measure_loop.py /home/sorin/data/evaluation/cyc/robots     # once: loop anchors of the robot recordings
    python tools/eval/check_eval.py robots                           # no-ground-truth mode
"""

import argparse
import csv
import fnmatch
import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

try:
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp
except ImportError:
    sys.exit("numpy / scipy not found: run with the venv, e.g. /home/sorin/dev/src/CyberCortex.AI/venv/bin/python " + " ".join(sys.argv))

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path("/home/sorin/data/evaluation/cyc")

FIRST_METHOD = "ThreadSlam"         # listed first; the others alphabetically
LC_SUFFIX = "_LC"                   # <method>_LC: the trajectory written at shutdown, after the loop closures (final_trajectory)
COVER_GAP_S = 1.0                   # an estimate gap longer than this leaves the ground truth uncovered
BLOCK_GAP_S = 1.0                   # RPE pairs do not span a gap of the matched poses longer than this
SCALE_FLAG = (0.8, 1.25)            # Sim(3) scale outside this range: flagged
MIN_POSES = 3                       # fewer matched poses: not evaluated
RECORD_SLACK_S = 10.0               # outputs this much newer than the run record: not from that run
RUNNING_S = 30.0                    # outputs written this recently without a newer record: run in progress
HUGE_M = 1e3                        # errors above 1 km are printed as such
MIN_COVER = 0.9                     # a run covering less of the ground-truth time counts as a failure in the rankings
COMPLETED = ("ok", "stale record", "no record")   # statuses of a run that finished (stale / no record: its outputs are there)
# No-ground-truth mode
ANCHORS_FILE = "loop_anchors.json"  # written by measure_loop.py into the sequence's folder
SPEED_WINDOW_S = 1.0                # speeds and path length from poses this far apart
MAX_SPEED_MPS = 5.0                 # 90th percentile of the speed above this: diverged (sequence.json "max_speed_mps")
PLANE_FLAG_M = 0.25                 # planar sequence: RMS distance from the fitted plane above this is flagged with !
PLANE_MIN_SPREAD_M = 0.5            # positions spread less than this in their 2nd direction: no plane fitted
PATH_RATIO = 2.0                    # path off the methods' median by more than this factor, either way: a failure
PATH_MIN_RUNS = 3                   # fewer completed runs (one per method) on a sequence: no path check


# ------------------------------------------------------------------------------------------------ trajectories
def load_tum(path):
    """(t [s], positions Nx3, quaternions Nx4 xyzw), sorted, duplicated stamps removed (the last one kept)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # empty file
        a = np.loadtxt(path, comments="#", ndmin=2)
    if a.size == 0:
        return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 4))
    a = a[np.argsort(a[:, 0], kind="stable")]
    keep = np.r_[np.diff(a[:, 0]) > 0, True]
    a = a[keep]
    return a[:, 0], a[:, 1:4], a[:, 4:8]


def bracketed(t_dense, t_query, max_gap):
    """Mask of the query stamps lying between two dense samples at most max_gap apart (or on a sample)."""
    idx = np.searchsorted(t_dense, t_query)
    ok = np.zeros(len(t_query), bool)
    inside = (idx > 0) & (idx < len(t_dense))
    gap = np.full(len(t_query), np.inf)
    gap[inside] = t_dense[idx[inside]] - t_dense[idx[inside] - 1]
    ok |= inside & (gap <= max_gap + 1e-9)
    exact = idx < len(t_dense)
    exact[exact] = t_dense[idx[exact]] == t_query[exact]
    return ok | exact


def interp_positions(t, p, tq):
    return np.stack([np.interp(tq, t, p[:, k]) for k in range(3)], 1)


def interp_rotations(t, q, tq):
    if len(t) == 1:
        return Rotation.from_quat(np.repeat(q, len(tq), 0))
    return Slerp(t, Rotation.from_quat(q))(np.clip(tq, t[0], t[-1]))


def umeyama(src, dst, with_scale):
    """s, R, t minimising |dst - (s R src + t)|^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = xs.var(0).sum()
    s = float(np.trace(np.diag(D) @ S) / var) if with_scale and var > 0 else 1.0
    return s, R, mu_d - s * R @ mu_s


# ------------------------------------------------------------------------------------------------ ground truth
@dataclass
class GroundTruth:
    t: np.ndarray
    p: np.ndarray
    q: np.ndarray               # None: positions only
    lever: np.ndarray           # point of the body frame the positions are of (ROVER prism), or None
    label: str
    max_gap: float              # gap between ground-truth samples that still allows interpolation


def load_ground_truth(seq_dir, meta, max_gap):
    if "ground_truth" in meta and meta["ground_truth"] is None:
        return None, "no ground truth"
    gt = meta.get("ground_truth") or {}
    body = gt.get("body_file")
    name = body or gt.get("file") or "groundtruth.txt"
    path = seq_dir / name
    if not path.exists():
        return None, f"no ground truth ({name} missing)"
    t, p, q = load_tum(path)
    if len(t) < 2:
        return None, f"no ground truth ({name} is empty)"
    has_rot = gt.get("orientation", True) and np.abs(q).sum(1).min() > 0.5
    lever = np.asarray(gt["gt_point_in_body_m"], float) if gt.get("gt_point_in_body_m") is not None else None
    if body:
        label = f"{name} (body frame B)"
    elif lever is not None:
        label = f"{name} (prism position, lever arm {np.linalg.norm(lever):.2f} m)"
    else:
        label = f"{name} ({gt.get('frame', 'frame as published')})"
    # Sparse ground truth (ROVER total station, ~4 Hz): interpolate across its own sampling interval
    gap = max(max_gap, 3.0 * float(np.median(np.diff(t))))
    return GroundTruth(t, p, q if has_rot else None, lever, label, gap), None


def gt_extent(gt, t0, t1):
    """Ground-truth time [s] (intervals <= its max gap) and path length [m] within [t0, t1]."""
    m = (gt.t >= t0) & (gt.t <= t1)
    t, p = gt.t[m], gt.p[m]
    if len(t) < 2:
        return 0.0, 0.0
    dt = np.diff(t)
    ok = dt <= gt.max_gap
    return float(dt[ok].sum()), float(np.linalg.norm(np.diff(p, axis=0), axis=1)[ok].sum())


def coverage(gt, t_est, t0, t1):
    """Share of the ground-truth time inside [t0, t1] where the estimate has poses at most COVER_GAP_S apart."""
    m = (gt.t >= t0) & (gt.t <= t1)
    tg = gt.t[m]
    if len(tg) < 2 or len(t_est) == 0:
        return 0.0
    dt = np.diff(tg)
    ok = dt <= gt.max_gap
    mid = 0.5 * (tg[1:] + tg[:-1])
    cov = bracketed(t_est, mid, COVER_GAP_S)
    total = dt[ok].sum()
    return float(dt[ok & cov].sum() / total) if total > 0 else 0.0


# ------------------------------------------------------------------------------------------------ evaluation
def associate(gt, t, p, q, max_gap):
    """Matched (t, gt positions, gt rotations | None, est positions, est rotations), at the sparser stream's stamps."""
    est_R = Rotation.from_quat(q)
    if gt.lever is not None:                            # the estimate moved to the measured point (prism)
        p = p + est_R.apply(gt.lever)
    # Sampling periods, not overall rates: the corridor ground truth has minutes-long gaps outside the mocap volume
    gt_denser = len(t) < 2 or np.median(np.diff(gt.t)) <= np.median(np.diff(t))
    if gt_denser:                                       # at the estimate's stamps
        m = bracketed(gt.t, t, gt.max_gap)
        tq = t[m]
        pg = interp_positions(gt.t, gt.p, tq)
        qg = interp_rotations(gt.t, gt.q, tq) if gt.q is not None else None
        pe, qe = p[m], est_R[np.flatnonzero(m)]
    else:                                               # at the ground truth's stamps
        m = bracketed(t, gt.t, max_gap)
        tq = gt.t[m]
        pg = gt.p[m]
        qg = Rotation.from_quat(gt.q[m]) if gt.q is not None else None
        pe = interp_positions(t, p, tq)
        qe = interp_rotations(t, q, tq)
    return tq, pg, qg, pe, qe


def evaluate(gt, t, p, q, args, t_offset=None, ate_only=False):
    t = t + (args.t_offset if t_offset is None else t_offset)
    tq, pg, qg, pe, qe = associate(gt, t, p, q, args.max_gap)
    n = len(tq)
    if n < MIN_POSES:
        return None
    s, R, tr = umeyama(pe, pg, args.align == "sim3")
    pa = s * pe @ R.T + tr
    ate = np.linalg.norm(pa - pg, axis=1)
    res = {"n": n, "t0": float(tq[0]), "t1": float(tq[-1]), "ate_rmse": float(np.sqrt((ate ** 2).mean()))}
    if ate_only:
        return res
    res.update(ate_mean=float(ate.mean()), ate_median=float(np.median(ate)), ate_max=float(ate.max()))
    res["scale"] = umeyama(pe, pg, True)[0] if args.align == "se3" else s
    qa = Rotation.from_matrix(R) * qe
    if qg is not None:
        rot = np.degrees((qg.inv() * qa).magnitude())
        res["rot_rmse"] = float(np.sqrt((rot ** 2).mean()))

    # RPE: pairs (i, j) with delta metres of ground-truth path between them, inside one block of matched poses
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pg, axis=0), axis=1))]
    block = np.r_[0, np.cumsum(np.diff(tq) > BLOCK_GAP_S)]
    j = np.searchsorted(seg, seg + args.delta)
    i = np.arange(n)
    ok = j < n
    i, j = i[ok], j[ok]
    ok = block[i] == block[j]
    i, j = i[ok], j[ok]
    if len(i):
        if qg is not None:
            dG_R = qg[i].inv() * qg[j]
            dG_t = qg[i].inv().apply(pg[j] - pg[i])
            dE_R = qa[i].inv() * qa[j]
            dE_t = qa[i].inv().apply(pa[j] - pa[i])
            e_t = np.linalg.norm(dG_R.inv().apply(dE_t - dG_t), axis=1)
            res["rpe_r"] = float(np.degrees((dG_R.inv() * dE_R).magnitude()).mean())
        else:                                           # no ground-truth orientation: displacement error in W
            e_t = np.linalg.norm((pa[j] - pa[i]) - (pg[j] - pg[i]), axis=1)
        res["rpe_t"] = float(e_t.mean())
        res["rpe_pairs"] = int(len(i))
    return res


def scan_offset(gt, t, p, q, args):
    best = None
    for off in np.arange(-args.scan_range, args.scan_range + 1e-9, args.scan_step):
        r = evaluate(gt, t, p, q, args, t_offset=args.t_offset + off, ate_only=True)
        if r and (best is None or r["ate_rmse"] < best[1]):
            best = (args.t_offset + off, r["ate_rmse"])
    return best


# ------------------------------------------------------------------------------------------------ no ground truth
@dataclass
class Anchors:
    t_i: np.ndarray
    t_j: np.ndarray
    t: np.ndarray               # translation of T_Bi_Bj, Nx3
    R: Rotation                 # rotation of T_Bi_Bj


@dataclass
class NoGt:
    why: str                    # why there is no ground truth
    anchors: Anchors            # None: not measured, or the sequence never comes back
    planar: bool
    max_speed: float
    t_cam: np.ndarray = None    # the recording's camera stamps [s] (None: not found)


def camera_stamps(seq):
    """The recording's camera stamps [s], sorted: timestamp_image_0 of the camera's data_descriptor.csv (the folder of
    the camera's calibration file in sequence.json "cyc_conf", else datastream_1). None if not found."""
    cal = (seq.meta.get("cyc_conf") or {}).get("CameraFront.CalibrationFile")
    desc = seq.dir / (Path(cal).parent.name if cal else "datastream_1") / "data_descriptor.csv"
    if not desc.exists():
        return None
    with open(desc, newline="") as f:
        t = [float(r["timestamp_image_0"]) / 1e3 for r in csv.DictReader(f) if (r.get("timestamp_image_0") or "").strip()]
    return np.unique(t) if len(t) >= 2 else None


def load_anchors(seq_dir):
    path = seq_dir / ANCHORS_FILE
    if not path.exists():
        return None
    pairs = json.loads(path.read_text()).get("pairs") or []
    if not pairs:
        return None
    return Anchors(np.array([x["t_i"] for x in pairs], float), np.array([x["t_j"] for x in pairs], float),
                   np.array([x["t"] for x in pairs], float), Rotation.from_quat([x["q"] for x in pairs]))


def span_coverage(t_est, t0, t1, t_cam=None):
    """Share of [t0, t1] between consecutive estimate stamps at most COVER_GAP_S apart. With the recording's camera stamps
    t_cam: on the camera's clock with the recording's own gaps (frames more than COVER_GAP_S apart) cut out, so that
    such a gap counts neither as covered nor as uncovered, and an estimate gap across it is measured without it."""
    if t_cam is not None:
        dt = np.diff(t_cam)
        clock = np.r_[0.0, np.cumsum(np.where(dt <= COVER_GAP_S, dt, 0.0))]
        t_est, t0, t1 = np.interp(t_est, t_cam, clock), np.interp(t0, t_cam, clock), np.interp(t1, t_cam, clock)
    if len(t_est) < 2 or t1 <= t0:
        return 0.0
    a, b = t_est[:-1], t_est[1:]
    ok = b - a <= COVER_GAP_S
    return float((np.clip(b[ok], t0, t1) - np.clip(a[ok], t0, t1)).sum() / (t1 - t0))


def evaluate_nogt(t, p, q, nogt, args):
    """Metrics of a trajectory without ground truth: loop drift (on the anchors), path, speed, plane, tilt."""
    t = t + args.t_offset
    res = {"n": len(t), "max_speed": nogt.max_speed}

    # Path and speeds from poses SPEED_WINDOW_S apart, not across gaps
    j = np.searchsorted(t, t + SPEED_WINDOW_S)
    i = np.flatnonzero(j < len(t))
    j = j[i]
    ok = t[j] - t[i] <= SPEED_WINDOW_S + COVER_GAP_S
    i, j = i[ok], j[ok]
    if len(i):
        res["v_p90"] = float(np.percentile(np.linalg.norm(p[j] - p[i], axis=1) / (t[j] - t[i]), 90))
    keep, last = [], -np.inf
    for k, tk in enumerate(t):
        if tk - last >= SPEED_WINDOW_S:
            keep.append(k)
            last = tk
    keep = np.array(keep)
    steps = np.linalg.norm(np.diff(p[keep], axis=0), axis=1)
    res["path"] = float(steps[np.diff(t[keep]) <= SPEED_WINDOW_S + COVER_GAP_S].sum())

    # Plane through the positions, and the body's attitude to it
    c = p - p.mean(0)
    _, S, Vt = np.linalg.svd(c, full_matrices=False)
    if len(t) >= 3 and S[1] / np.sqrt(len(t)) >= PLANE_MIN_SPREAD_M:
        normal = Vt[2]
        res["plane_rms"] = float(np.sqrt(((c @ normal) ** 2).mean()))
        up = Rotation.from_quat(q).inv().apply(normal)              # the plane's normal in the body frame
        mean_up = up.mean(0) / np.linalg.norm(up.mean(0))
        tilt = np.degrees(np.arccos(np.clip(up @ mean_up, -1.0, 1.0)))
        res["tilt_rms"] = float(np.sqrt((tilt ** 2).mean()))

    # Loop drift: the estimated T_Bi_Bj against the measured one, on the pairs inside the trajectory
    a = nogt.anchors
    if a is not None:
        res["anchor_pairs"] = len(a.t_i)
        m = np.flatnonzero(bracketed(t, a.t_i, args.max_gap) & bracketed(t, a.t_j, args.max_gap))
        if len(m):
            ti, tj = a.t_i[m], a.t_j[m]
            Ri, Rj = interp_rotations(t, q, ti), interp_rotations(t, q, tj)
            t_rel = Ri.inv().apply(interp_positions(t, p, tj) - interp_positions(t, p, ti))
            e_t = np.linalg.norm(t_rel - a.t[m], axis=1)
            e_r = np.degrees((a.R[m].inv() * (Ri.inv() * Rj)).magnitude())
            res["_pairs"] = (m, e_t, e_r)                       # per pair, for common_pairs()
            res.update(drift_t=float(np.median(e_t)), drift_r=float(np.median(e_r)), drift_pairs=len(m))
    return res


def common_pairs(rows):
    """Loop drift of each run on the anchor pairs that all the completed runs cover, so that they compare like for like
    (the inertial methods start later, and the early pairs are not theirs). A run not covering all of them: on its
    share of them. Number of common pairs, or None (fewer than 2 completed runs, or none in common: own pairs kept)."""
    done = [r for r in rows if not failure(r) and "_pairs" in r.res]
    if len(done) < 2:
        return None
    common = set.intersection(*(set(r.res["_pairs"][0].tolist()) for r in done))
    if not common:
        return None
    for r in rows:
        if "_pairs" not in r.res:
            continue
        m, e_t, e_r = r.res["_pairs"]
        k = np.isin(m, list(common))
        if k.any():
            r.res.update(drift_t=float(np.median(e_t[k])), drift_r=float(np.median(e_r[k])), drift_pairs=int(k.sum()))
    return len(common)


def path_medians(rows, runs):
    """Gives each run of rows the median path of the methods, which failure() checks it against: the median of the
    completed runs, when there are at least PATH_MIN_RUNS of them. runs: one per method with a result on the sequence
    (the <method>_LC ones left out: the same run after its loop closures), whatever --methods selects, so that a run
    fails the check alike in every table. Before common_pairs(): a run with its path off does not decide the common
    pairs."""
    paths = [r.res["path"] for r in runs if not failure(r) and "path" in r.res and not r.method.endswith(LC_SUFFIX)]
    if len(paths) < PATH_MIN_RUNS or np.median(paths) <= 0.0:
        return
    for r in rows:
        if "path" in r.res:
            r.res["path_median"] = float(np.median(paths))


# ------------------------------------------------------------------------------------------------ results on disk
@dataclass
class Sequence:
    dataset: str
    name: str
    dir: Path
    meta: dict


@dataclass
class Row:
    method: str
    status: str = "not run"
    run_time: str = ""
    poses: int = 0
    frames: int = None
    frames_valid: int = None
    ms_mean: float = None
    ms_p95: float = None
    cover: float = None
    res: dict = field(default_factory=dict)
    offset: tuple = None
    note: str = ""
    flag: bool = False          # printed with ! (scale off; off the floor plane)
    nogt: bool = False          # evaluated without ground truth


def discover_sequences(data_root):
    seqs = []
    for sj in sorted(data_root.glob("*/*/sequence.json")):
        if sj.parent.name.endswith(".partial"):
            continue
        seqs.append(Sequence(sj.parent.parent.name, sj.parent.name, sj.parent, json.loads(sj.read_text())))
    return seqs


def methods_in(out_dir, seq_names):
    """Methods with a result in a dataset's output folder (run records or trajectory files)."""
    found = set()
    for p in out_dir.glob("runs/*.json"):
        try:
            found.add(json.loads(p.read_text())["method"])
        except (OSError, ValueError, KeyError):
            pass
    for s in seq_names:
        for p in out_dir.glob(f"*_trajectory_{s}.txt"):
            found.add(p.name[: -len(f"_trajectory_{s}.txt")])
    return found


def method_order(names):
    def key(m):
        base = m[: -len(LC_SUFFIX)] if m.endswith(LC_SUFFIX) else m
        return (base != FIRST_METHOD, base, m != base)
    return sorted(names, key=key)


def read_timing(path):
    """(rows, rows with a pose, mean ms, p95 ms) of a timing CSV."""
    ms, valid = [], 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                ms.append(float(r["track_ms"]))
                valid += r.get("pose_valid", "0").strip() == "1"
            except (KeyError, ValueError):
                pass
    if not ms:
        return 0, 0, None, None
    return len(ms), valid, float(np.mean(ms)), float(np.percentile(ms, 95))


def evaluate_row(method, seq, out_dir, gt, nogt, args):
    row = Row(method, nogt=gt is None)
    base = method[: -len(LC_SUFFIX)] if method.endswith(LC_SUFFIX) else method
    run_json = out_dir / "runs" / f"{base}_{seq.name}.json"
    traj = out_dir / f"{method}_trajectory_{seq.name}.txt"
    if run_json.exists():
        try:
            info = json.loads(run_json.read_text())
            row.status, row.run_time = info.get("status", "?"), info.get("time", "")[5:16]
        except (OSError, ValueError):
            row.status = "?"
    elif traj.exists():
        row.status = "no record"
    # run_eval.py empties the outputs when a run starts and writes the record when it ends: newer outputs = in progress
    if traj.exists() and (not run_json.exists() or traj.stat().st_mtime > run_json.stat().st_mtime + RECORD_SLACK_S):
        if time.time() - traj.stat().st_mtime < RUNNING_S:
            row.status = "running?"
        elif run_json.exists():
            row.status = "stale record"
        row.run_time = time.strftime("%m-%d %H:%M", time.localtime(traj.stat().st_mtime))
    if not traj.exists():
        return row
    if method == base:
        timing = out_dir / f"{method}_timing_{seq.name}.csv"
        if timing.exists():
            row.frames, row.frames_valid, row.ms_mean, row.ms_p95 = read_timing(timing)

    t, p, q = load_tum(traj)
    row.poses = len(t)
    if len(t) == 0:
        row.note = "no poses"
        return row
    if gt is None:
        t0, t1 = float(seq.meta.get("t_first_s", t[0])), float(seq.meta.get("t_last_s", t[-1]))
        row.cover = span_coverage(t + args.t_offset, t0, t1, nogt.t_cam)
        if len(t) < MIN_POSES:
            row.note = "too few poses"
            return row
        row.res = evaluate_nogt(t, p, q, nogt, args)
        if nogt.planar and row.res.get("plane_rms", 0.0) > PLANE_FLAG_M:
            row.flag, row.note = True, f"off the floor plane (RMS {row.res['plane_rms']:.2f} m): drift in height?"
        return row
    t0, t1 = float(seq.meta.get("t_first_s", gt.t[0])), float(seq.meta.get("t_last_s", gt.t[-1]))
    row.cover = coverage(gt, t + args.t_offset, t0, t1)
    res = evaluate(gt, t, p, q, args)
    if res is None:
        row.note = "no pose inside the ground truth"
        return row
    row.res = res
    if not (SCALE_FLAG[0] <= res["scale"] <= SCALE_FLAG[1]):
        row.flag, row.note = True, "scale off: diverged / wrong metric scale?"
    if args.scan_offset:
        row.offset = scan_offset(gt, t, p, q, args)
    return row


# ------------------------------------------------------------------------------------------------ ranking
def failure(r):
    """Why a run counts as a failure in the rankings ('' when it completed)."""
    if r.status not in COMPLETED:
        return r.status
    if not r.res:
        return "no poses" if r.nogt or not r.poses else "no gt"
    if r.nogt and r.res.get("v_p90", 0.0) > r.res["max_speed"]:
        return "diverged"
    if r.cover is not None and r.cover < MIN_COVER:
        return f"cover {r.cover:.0%}"
    if r.nogt and "path_median" in r.res and not 1.0 / PATH_RATIO <= r.res["path"] / r.res["path_median"] <= PATH_RATIO:
        return f"path {r.res['path'] / r.res['path_median']:.2f}x"
    if r.nogt and r.res.get("anchor_pairs") and "drift_t" not in r.res:
        return "no loop pose"
    return ""


def score(r):
    """What the completed runs rank by: ATE RMSE, or loop drift without ground truth (None: nothing to rank by)."""
    return r.res.get("drift_t") if r.nogt else r.res.get("ate_rmse")


def ranked(rows):
    """The completed runs in ranking order and their places (shared when there is nothing to rank by)."""
    done = [r for r in rows if not failure(r)]
    if any(score(r) is None for r in done):
        return done, {r.method: (len(done) + 1) / 2.0 for r in done}
    done.sort(key=score)
    return done, {r.method: float(i + 1) for i, r in enumerate(done)}


def sequence_ranks(rows):
    """Rank of each method on one sequence: the completed runs 1..k by ATE RMSE (loop drift without ground truth), the
    failures share the places after them (fractional rank, as for ties: 2 failures after 5 completed runs both get 6.5)."""
    done, ranks = ranked(rows)
    fail_rank = len(done) + (len(rows) - len(done) + 1) / 2.0
    return {r.method: ranks.get(r.method, fail_rank) for r in rows}


# ------------------------------------------------------------------------------------------------ printing
def fmt(v, spec, scale=1.0, none="-"):
    return none if v is None else format(v * scale, spec)


def fmt_m(v, none="-"):
    """Metres; a diverged run's km-scale error as '>1km'."""
    return none if v is None else ">1km" if v >= HUGE_M else f"{v:.3f}"


def fmt_cm(v, none="-"):
    """Metres as cm; a diverged run's km-scale error as '>1km'."""
    return none if v is None else ">1km" if v >= HUGE_M else f"{v * 100:.1f}"


def print_table(seq, gt_label, gt_time, gt_path, rows, args):
    print(f"\n{seq.dataset}/{seq.name}   ground truth: {gt_label}")
    print(f"  {gt_time:.1f} s and {gt_path:.1f} m of ground truth in the run; {args.align.upper()} alignment; "
          f"RPE over {args.delta:g} m" + (f"; t_offset {args.t_offset:+.3f} s" if args.t_offset else ""))
    # Rows in ranking order: the completed runs by ATE RMSE, then the failures (x; with their ATE if they have one)
    done = sorted((r for r in rows if not failure(r)), key=lambda r: r.res["ate_rmse"])
    failed = sorted((r for r in rows if failure(r) and r.res), key=lambda r: r.res["ate_rmse"])
    rank = {r.method: str(i + 1) for i, r in enumerate(done)}
    rank.update({r.method: "x" for r in rows if failure(r) and (r.res or r.status != "not run")})
    rows = done + failed + [r for r in rows if failure(r) and not r.res]
    frames_total = seq.meta.get("frames")

    head = ["#", "method", "status", "run at", "poses", "cover", "ATE m", "mean", "max", "rot deg",
            "RPE cm", "RPE deg", "scale", "frames", "ms mean", "ms p95"]
    if args.scan_offset:
        head += ["best dt s", "ATE@dt"]
    lines = []
    for r in rows:
        x = r.res
        scale = fmt(x.get("scale"), ".3f")
        if x and r.flag:
            scale += "!"
        frames = "-" if r.frames is None else f"{r.frames}/{frames_total}" if frames_total else str(r.frames)
        line = [rank.get(r.method, ""), r.method, r.status, r.run_time,
                f"{x['n']}/{r.poses}" if x else str(r.poses) if r.poses else "-",
                fmt(r.cover, ".0%"),
                fmt_m(x.get("ate_rmse")), fmt_m(x.get("ate_mean")), fmt_m(x.get("ate_max")),
                fmt(x.get("rot_rmse"), ".2f"), fmt_cm(x.get("rpe_t")), fmt(x.get("rpe_r"), ".2f"),
                scale, frames, fmt(r.ms_mean, ".1f"), fmt(r.ms_p95, ".1f")]
        if args.scan_offset:
            line += [fmt(r.offset[0] if r.offset else None, "+.2f"), fmt_m(r.offset[1] if r.offset else None)]
        lines.append(line)
    widths = [max(len(h), *(len(l[k]) for l in lines)) for k, h in enumerate(head)]
    left = {1, 2, 3}
    def show(cells):
        return "  " + "  ".join(c.ljust(w) if k in left else c.rjust(w) for k, (c, w) in enumerate(zip(cells, widths)))
    print(show(head))
    print("  " + "  ".join("-" * w for w in widths))
    for l in lines:
        print(show(l))
    for r in rows:
        if r.note:
            print(f"  {r.method}: {r.note}")
        if r.res and r.status in COMPLETED and failure(r):
            print(f"  {r.method}: {failure(r)} of the ground-truth time (< {MIN_COVER:.0%}): ranked as a failure")


def print_table_nogt(seq, nogt, n_common, rows, args):
    a = nogt.anchors
    floor = f"flat floor (plane RMS above {PLANE_FLAG_M * 100:.0f} cm flagged !)" if nogt.planar else "no flat-floor check"
    if a is not None:
        gap = a.t_j - a.t_i
        print(f"\n{seq.dataset}/{seq.name}   {nogt.why}: loop drift on the {len(gap)} frame pairs of {ANCHORS_FILE} "
              f"({gap.min():.0f}-{gap.max():.0f} s apart)")
        on = (f"the {n_common} pairs that all the completed runs cover (a failure: its share of them)" if n_common
              else "the pairs each run covers")
        print(f"  drift on {on}; diverged: speed above {nogt.max_speed:g} m/s 10% of the time; {floor}"
              + (f"; t_offset {args.t_offset:+.3f} s" if args.t_offset else ""))
    else:
        print(f"\n{seq.dataset}/{seq.name}   {nogt.why}; no {ANCHORS_FILE} (measure_loop.py; or the sequence never comes back): "
              "no loop drift, the completed runs are not ranked")
        print(f"  diverged: speed above {nogt.max_speed:g} m/s 10% of the time; {floor}")
    med = next((r.res["path_median"] for r in rows if "path_median" in r.res), None)
    print(f"  path: a run off the methods' median of {med:.1f} m by more than {PATH_RATIO:g}x either way is a failure "
          f"(median of the completed runs of all the methods, *{LC_SUFFIX} left out)" if med is not None else
          f"  path: not checked (fewer than {PATH_MIN_RUNS} completed runs of all the methods, *{LC_SUFFIX} left out)")
    done, places = ranked(rows)
    failed = sorted((r for r in rows if failure(r) and r.res), key=lambda r: (score(r) is None, score(r) or 0.0))
    rank = {m: ("=" if a is None else f"{v:.0f}") for m, v in places.items()}
    rank.update({r.method: "x" for r in rows if failure(r) and (r.res or r.status != "not run")})
    rows = done + failed + [r for r in rows if failure(r) and not r.res]
    frames_total = seq.meta.get("frames")

    head = ["#", "method", "status", "run at", "poses", "cover", "drift cm", "drift deg", "pairs", "path m", "v p90",
            "plane cm", "tilt deg", "frames", "ms mean", "ms p95"]
    lines = []
    for r in rows:
        x = r.res
        plane = fmt_cm(x.get("plane_rms")) + ("!" if r.flag else "")
        pairs = f"{x.get('drift_pairs', 0)}/{x['anchor_pairs']}" if x.get("anchor_pairs") else "-"
        frames = "-" if r.frames is None else f"{r.frames}/{frames_total}" if frames_total else str(r.frames)
        lines.append([rank.get(r.method, ""), r.method, r.status, r.run_time, str(r.poses) if r.poses else "-",
                      fmt(r.cover, ".0%"), fmt_cm(x.get("drift_t")), fmt(x.get("drift_r"), ".2f"), pairs,
                      fmt(x.get("path"), ".1f"), fmt(x.get("v_p90"), ".2f"), plane, fmt(x.get("tilt_rms"), ".1f"),
                      frames, fmt(r.ms_mean, ".1f"), fmt(r.ms_p95, ".1f")])
    widths = [max(len(h), *(len(l[k]) for l in lines)) for k, h in enumerate(head)]
    left = {1, 2, 3}
    def show(cells):
        return "  " + "  ".join(c.ljust(w) if k in left else c.rjust(w) for k, (c, w) in enumerate(zip(cells, widths)))
    print(show(head))
    print("  " + "  ".join("-" * w for w in widths))
    for l in lines:
        print(show(l))
    for r in rows:
        why = failure(r) if r.res and r.status in COMPLETED else ""
        if r.note and not (r.flag and failure(r)):         # off the floor plane: said of the runs that count only
            print(f"  {r.method}: {r.note}")
        if why == "diverged":
            print(f"  {r.method}: diverged (speed {r.res['v_p90']:.1f} m/s or more 10% of the time): ranked as a failure")
        elif why == "no loop pose":
            print(f"  {r.method}: no pose at both frames of any loop pair: ranked as a failure")
        elif why.startswith("path"):
            print(f"  {r.method}: path {r.res['path']:.1f} m, {why[5:]} the median: stalled or drifting, ranked as a failure")
        elif why:
            print(f"  {r.method}: {why} of the recording's camera time (< {MIN_COVER:.0%}): ranked as a failure")


def print_summary(seqs, table, methods, nogt=False):
    """Sequence x method ATE RMSE [m] (loop drift [m] for the sequences without ground truth). Methods ranked by their
    mean rank over the sequences, failures counted."""
    names = [f"{s.dataset}/{s.name}" for s in seqs]
    # A method missing from a sequence's table (not in that dataset) is a failure there too: "not run"
    rows_of = {n: {m: table.get((s.dataset, s.name), {}).get(m) or Row(m, nogt=nogt) for m in methods} for s, n in zip(seqs, names)}
    ranks = {n: sequence_ranks(list(rows_of[n].values())) for n in names}
    metric = "loop drift" if nogt else "ATE"
    med_key = f"median {metric} (failure = inf)"

    def mean_rank(m):
        return float(np.mean([ranks[n][m] for n in names]))

    def median_score(m):
        # Failures count as an infinite error: a method failing on half of the sequences or more has no finite median.
        # Completed runs with nothing to rank by (no loop anchors) are left out; none left: nan
        v = [np.inf if failure(rows_of[n][m]) else score(rows_of[n][m]) for n in names]
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else np.nan

    def sort_med(m):
        med = median_score(m)
        return np.inf if np.isnan(med) else med

    methods = sorted(methods, key=lambda m: (mean_rank(m), sort_med(m)))
    if nogt:
        print(f"\nSummary, sequences without ground truth: loop drift [m]; methods ranked by their mean rank over the sequences. "
              f"On each sequence the completed runs rank by loop drift and the failures (status, diverged, cover < {MIN_COVER:.0%}, "
              f"path off the methods' median by more than {PATH_RATIO:g}x, no pose at any loop pair) share the last places; "
              "ok: completed, no loop anchors to rank by."
              " * best completed run of the sequence; ! off the floor plane")
    else:
        print("\nSummary: ATE RMSE [m]; methods ranked by their mean rank over the sequences. On each sequence the completed runs"
              f" rank by ATE RMSE and the failures (status, no pose inside the ground truth, cover < {MIN_COVER:.0%}) share the last places."
              " * best completed run of the sequence; ! scale off")
    w0 = max(len("sequence"), len(med_key), *(len(n) for n in names))
    cells = {}
    for n in names:
        rows = rows_of[n]
        vals = {m: score(r) for m, r in rows.items() if not failure(r) and score(r) is not None}
        best = min(vals, key=vals.get) if vals else None
        for m in methods:
            r, why = rows[m], failure(rows[m])
            if why:
                cells[n, m] = why
            elif score(r) is None:
                cells[n, m] = "ok" + ("!" if r.flag else "")
            else:
                cells[n, m] = fmt_m(score(r)) + ("!" if r.flag else "") + ("*" if m == best else "")
    agg, keys = {}, ("mean rank", "completed", med_key, "flagged !")
    for m in methods:
        rs = [rows_of[n][m] for n in names]
        med = median_score(m)
        agg["mean rank", m] = f"{mean_rank(m):.2f}"
        agg["completed", m] = f"{sum(1 for r in rs if not failure(r))}/{len(names)}"
        agg[med_key, m] = "-" if np.isnan(med) else fmt_m(med) if np.isfinite(med) else "failed"
        agg["flagged !", m] = str(sum(1 for r in rs if not failure(r) and r.flag))
    widths = {m: max(len(m), *(len(cells[n, m]) for n in names), *(len(agg[k, m]) for k in keys)) for m in methods}
    print("  " + "sequence".ljust(w0) + "  " + "  ".join(m.rjust(widths[m]) for m in methods))
    print("  " + "-" * w0 + "  " + "  ".join("-" * widths[m] for m in methods))
    for n in names:
        print("  " + n.ljust(w0) + "  " + "  ".join(cells[n, m].rjust(widths[m]) for m in methods))
    print("  " + "-" * w0 + "  " + "  ".join("-" * widths[m] for m in methods))
    for k in keys:
        print("  " + k.ljust(w0) + "  " + "  ".join(agg[k, m].rjust(widths[m]) for m in methods))


CSV_COLS = ["dataset", "sequence", "method", "status", "run_time", "poses", "n", "cover", "ate_rmse", "ate_mean",
            "ate_median", "ate_max", "rot_rmse", "rpe_t", "rpe_r", "rpe_pairs", "scale",
            "drift_t", "drift_r", "drift_pairs", "anchor_pairs", "path", "path_median", "v_p90", "plane_rms", "tilt_rms",
            "frames", "frames_valid", "ms_mean", "ms_p95", "best_t_offset", "ate_rmse_at_best_offset", "failure", "note"]


def csv_row(seq, r):
    d = {"dataset": seq.dataset, "sequence": seq.name, "method": r.method, "status": r.status, "run_time": r.run_time,
         "poses": r.poses, "cover": r.cover, "frames": r.frames, "frames_valid": r.frames_valid,
         "ms_mean": r.ms_mean, "ms_p95": r.ms_p95, "failure": failure(r), "note": r.note, **r.res}
    if r.offset:
        d["best_t_offset"], d["ate_rmse_at_best_offset"] = r.offset
    return d


# ------------------------------------------------------------------------------------------------ main
def split(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", metavar="DATASET",
                    help="dataset folder(s) in --data, e.g. vcu_rvi tum_rgbd rover, or 'all' (none: list the datasets)")
    ap.add_argument("--methods", help="comma list (default: every method with a result in the dataset)")
    ap.add_argument("--seqs", help="comma list of sequence names or patterns, e.g. 'lab-simple*,freiburg1_desk'")
    ap.add_argument("--all-seqs", action="store_true", help="also list the selected sequences without any result")
    ap.add_argument("--align", choices=("se3", "sim3"), default="se3", help="alignment for ATE / RPE (default se3)")
    ap.add_argument("--delta", type=float, default=1.0, help="RPE distance [m] (default 1)")
    ap.add_argument("--t-offset", type=float, default=0.0, help="added to the estimate's timestamps [s]")
    ap.add_argument("--scan-offset", action="store_true", help="also find the time offset minimising the ATE")
    ap.add_argument("--scan-range", type=float, default=0.2, help="[s] (default +-0.2)")
    ap.add_argument("--scan-step", type=float, default=0.01, help="[s] (default 0.01)")
    ap.add_argument("--max-gap", type=float, default=0.2,
                    help="largest gap between samples that is interpolated [s] (default 0.2; sparse ground truth: 3x its period)")
    ap.add_argument("--no-lc", action="store_true", help="leave out the <method>_LC trajectories (written at shutdown, after the loop closures)")
    ap.add_argument("--planar", action="store_true",
                    help="no ground truth: every sequence is on a flat floor (default: sequence.json \"planar\")")
    ap.add_argument("--max-speed", type=float,
                    help=f"no ground truth: speed [m/s] above which a run has diverged (default: sequence.json \"max_speed_mps\", else {MAX_SPEED_MPS:g})")
    ap.add_argument("--csv", type=Path, help="also write the metrics to this CSV file (metres, degrees)")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help=f"converted datablocks (default {DEFAULT_DATA})")
    ap.add_argument("--out", type=Path, default=REPO / "logs" / "eval", help="run_eval.py's output folder")
    args = ap.parse_args()

    out_root = args.out.resolve()
    seqs = discover_sequences(args.data)
    available = sorted({s.dataset for s in seqs})
    if not args.datasets:
        print(f"Datasets in {args.data} (results in {out_root}; select one or more, or 'all'):")
        for d in available:
            names = [s.name for s in seqs if s.dataset == d]
            with_res = sum(1 for n in names if any((out_root / d).glob(f"*_trajectory_{n}.txt")))
            ms = method_order(methods_in(out_root / d, names)) if (out_root / d).is_dir() else []
            print(f"  {d:12s} {len(names):3d} sequences, {with_res:3d} with results" + (f"  ({', '.join(ms)})" if ms else ""))
        return 0
    if "all" not in args.datasets:
        unknown = set(args.datasets) - set(available)
        if unknown:
            sys.exit(f"unknown dataset(s): {', '.join(sorted(unknown))}; available: {', '.join(available)}, all")
        seqs = [s for s in seqs if s.dataset in args.datasets]
    if args.seqs:
        pats = split(args.seqs)
        seqs = [s for s in seqs if any(fnmatch.fnmatch(s.name, p) for p in pats)]
    if not seqs:
        sys.exit("no sequence selected")

    wanted = split(args.methods)
    table, shown, all_methods, csv_rows = {}, [], set(), []
    for ds in sorted({s.dataset for s in seqs}):
        ds_seqs = [s for s in seqs if s.dataset == ds]
        out_dir = out_root / ds
        methods = methods_in(out_dir, [s.name for s in ds_seqs]) if out_dir.is_dir() else set()
        path_methods = method_order(m for m in methods if not m.endswith(LC_SUFFIX))    # path_medians(): all of them
        if wanted:
            methods = {m for m in methods if m in wanted or (m.endswith(LC_SUFFIX) and m[: -len(LC_SUFFIX)] in wanted)} | set(wanted)
        if args.no_lc:
            methods = {m for m in methods if not m.endswith(LC_SUFFIX)}
        methods = method_order(methods)
        for seq in ds_seqs:
            has_result = any(out_dir.glob(f"*_trajectory_{seq.name}.txt")) or any(out_dir.glob(f"runs/*_{seq.name}.json"))
            if not has_result and not args.all_seqs:
                continue
            gt, why = load_ground_truth(seq.dir, seq.meta, args.max_gap)
            nogt = None
            if gt is None:
                max_speed = args.max_speed or float(seq.meta.get("max_speed_mps") or MAX_SPEED_MPS)
                nogt = NoGt(why, load_anchors(seq.dir), args.planar or bool(seq.meta.get("planar")), max_speed,
                            camera_stamps(seq))
            rows = [evaluate_row(m, seq, out_dir, gt, nogt, args) for m in methods]
            if gt is not None:
                gt_time, gt_path = gt_extent(gt, float(seq.meta.get("t_first_s", gt.t[0])), float(seq.meta.get("t_last_s", gt.t[-1])))
                print_table(seq, gt.label, gt_time, gt_path, rows, args)
            else:
                by_method = {r.method: r for r in rows}
                path_medians(rows, [by_method[m] if m in by_method else evaluate_row(m, seq, out_dir, gt, nogt, args)
                                    for m in path_methods])
                print_table_nogt(seq, nogt, common_pairs(rows), rows, args)
            table[(seq.dataset, seq.name)] = {r.method: r for r in rows}
            shown.append((seq, gt is None))
            all_methods.update(methods)
            csv_rows += [csv_row(seq, r) for r in rows]

    if not shown:
        sys.exit(f"no results in {out_root} for the selected sequences (--all-seqs lists them anyway)")
    # One summary for the sequences with ground truth (ATE), one for those without (loop drift): the two do not mix
    for nogt in (False, True):
        group = [s for s, n in shown if n == nogt]
        if len(group) > 1:
            methods = {m for s in group for m in table[(s.dataset, s.name)]}
            print_summary(group, table, method_order(methods), nogt)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(csv_rows)
        print(f"\nmetrics written to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
