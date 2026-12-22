#!/usr/bin/env python3
# Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
# Author: Sorin Mihai Grigorescu
"""
Writes sequence.json for CyC recordings copied as is into the evaluation data (e.g. <data>/robots/<sequence>/), so that
run_eval.py and check_eval.py find them. The converted public datasets get theirs from cyc_convert.py.

Read from the datablock: duration (sampling_timestamps_sync.csv), camera frames and rate (datastream_1), IMU samples and
rate (datastream_8, the median spacing of the samples' own timestamps). Ground truth: groundtruth.txt (TUM) when the
folder has one, none otherwise: check_eval.py then evaluates it in its no-ground-truth mode (loop drift on the
loop_anchors.json of measure_loop.py, divergence, flat-floor check).
A sequence.json that exists is kept (--force rewrites it); --planar and --max-speed are set in it all the same.

    python tools/eval/make_sequence_json.py /home/sorin/data/evaluation/cyc/robots
    python tools/eval/make_sequence_json.py /home/sorin/data/evaluation/cyc/robots --seqs 'drone*' --dry-run
    python tools/eval/make_sequence_json.py /home/sorin/data/evaluation/cyc/robots --seqs 'wheeled*,humanoid*' --planar
"""

import argparse
import csv
import fnmatch
import json
import statistics
import sys
from pathlib import Path


def read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:                        # an empty datastream (e.g. a Lidar that recorded nothing)
        return [], []
    return rows[0], [r for r in rows[1:] if r]


def sync_info(seq):
    """Replay span [ms], and per datastream column: the number of samples the sync file dispatches."""
    hdr, rows = read_rows(seq / "sampling_timestamps_sync.csv")
    t = [int(r[0]) for r in rows]
    counts = {col: sum(1 for r in rows if r[j] != "-1") for j, col in enumerate(hdr[1:], 1)}
    return t[0], t[-1], counts


def camera_info(seq):
    _, rows = read_rows(seq / "datastream_1" / "data_descriptor.csv")
    t = [int(r[2]) for r in rows]      # timestamp_image_0: the clock the filters (and their trajectories) use
    span = (t[-1] - t[0]) / 1000.0 if len(t) > 1 else 0.0
    return {"frames": len(rows), "camera_rate_hz": round((len(t) - 1) / span, 1) if span > 0 else None,
            "t_first_s": t[0] / 1000.0, "t_last_s": t[-1] / 1000.0}


def imu_info(seq):
    ds = seq / "datastream_8"
    if not (ds / "data_descriptor.csv").exists():
        return None
    _, rows = read_rows(ds / "data_descriptor.csv")
    stamps = []
    for r in rows:
        with open(ds / r[2], newline="") as f:
            for line in f:
                head = line.split(",", 1)[0].strip()
                if head and head[0].isdigit():
                    stamps.append(float(head))
    stamps.sort()
    dt = [b - a for a, b in zip(stamps, stamps[1:]) if b > a]
    rate = round(1000.0 / statistics.median(dt)) if dt else None
    return {"imu_samples": len(stamps), "imu_rate_hz": rate,
            "imu_t_first_s": stamps[0] / 1000.0 if stamps else None, "imu_t_last_s": stamps[-1] / 1000.0 if stamps else None}


def make(seq):
    t0, t1, sync_counts = sync_info(seq)
    meta = {"dataset": seq.parent.name, "sequence": seq.name, "source": "CyberCortex.AI recording",
            **camera_info(seq), "duration_s": round((t1 - t0) / 1000.0, 3)}
    imu = imu_info(seq)
    if imu:
        meta.update(imu)
    notes = []
    for col, n in sync_counts.items():       # each non -1 sync entry dispatches the next row of the datastream
        desc = seq / col / "data_descriptor.csv"
        if desc.exists():
            rows = len(read_rows(desc)[1])
            if rows != n and abs(rows - n) > 2:
                notes.append(f"{col}: {n} sync entries but {rows} rows in data_descriptor.csv: the replay is out of step")
    meta["notes"] = notes
    gt = seq / "groundtruth.txt"
    meta["ground_truth"] = {"file": gt.name, "orientation": True} if gt.exists() else None
    meta["cyc_conf"] = {"Core.ReplayDB": str(seq),
                        "CameraFront.CalibrationFile": str(seq / "datastream_1" / "calibration.cal")}
    if imu:
        meta["cyc_conf"]["Imu.calibration"] = str(seq / "datastream_8" / "calibration.cal")
        meta["cyc_conf"]["baselines.imu_rate"] = imu["imu_rate_hz"]
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_dir", type=Path, help="folder of sequences, e.g. /home/sorin/data/evaluation/cyc/robots")
    ap.add_argument("--seqs", help="comma list of sequence names or patterns (default: every sequence)")
    ap.add_argument("--force", action="store_true", help="rewrite an existing sequence.json")
    ap.add_argument("--planar", action="store_true",
                    help="the robot moves on a flat floor (\"planar\": true; check_eval.py flags runs off the floor plane)")
    ap.add_argument("--max-speed", type=float,
                    help="speed [m/s] the robot never reaches (\"max_speed_mps\"; check_eval.py: faster runs have diverged)")
    ap.add_argument("--dry-run", action="store_true", help="print, write nothing")
    args = ap.parse_args()
    props = {**({"planar": True} if args.planar else {}),
             **({"max_speed_mps": args.max_speed} if args.max_speed else {})}

    pats = [p.strip() for p in args.seqs.split(",")] if args.seqs else ["*"]
    seqs = [d for d in sorted(args.dataset_dir.iterdir())
            if (d / "sampling_timestamps_sync.csv").exists() and any(fnmatch.fnmatch(d.name, p) for p in pats)]
    if not seqs:
        sys.exit(f"no datablock (sampling_timestamps_sync.csv) in {args.dataset_dir}")
    for seq in seqs:
        out = seq / "sequence.json"
        if out.exists() and not args.force:
            if not props:
                print(f"{seq.name}: sequence.json exists, kept")
                continue
            meta = {**json.loads(out.read_text()), **props}
            print(f"{seq.name}: sequence.json exists, set " + ", ".join(f"{k} = {json.dumps(v)}" for k, v in props.items()))
            if not args.dry_run:
                out.write_text(json.dumps(meta, indent=2) + "\n")
            continue
        meta = {**make(seq), **props}
        imu = f"IMU {meta['imu_rate_hz']} Hz" if meta.get("imu_rate_hz") else "no IMU"
        print(f"{seq.name}: {meta['duration_s']:.1f} s, {meta['frames']} frames @ {meta['camera_rate_hz']} Hz, {imu}, "
              f"ground truth: {'yes' if meta['ground_truth'] else 'none'}")
        for n in meta["notes"]:
            print(f"    warning: {n}")
        if not args.dry_run:
            out.write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
