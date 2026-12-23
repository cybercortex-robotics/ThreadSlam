#!/usr/bin/env python3
# Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
# Author: Sorin Mihai Grigorescu
"""
Packs the evaluation of the paper for the editors and reviewers: the outputs of run_eval.py on the datasets of the
paper (DATASETS), the part of the converted sequences that check_eval.py reads, the evaluation code, and the tables
computed from the archive itself.

Writes, in <dest>:
    ThreadSLAM_eval/                         the archive, unpacked (to look at before uploading)
        README.md                            for the reviewers: contents, file formats, how to recompute each table
        results/<dataset>/                   run_eval.py's layout: trajectories, timing, confs/, runs/, logs/
        results/runs.csv                     one row per archived run (rebuilt from runs/*.json)
        ground_truth/<dataset>/<sequence>/   sequence.json, ground truth, loop_anchors.json, calibration files, and the
                                             camera's data_descriptor.csv of the sequences without ground truth
        tables/<dataset>.txt, .csv           check_eval.py's tables and metrics, computed on the archive
        provenance.csv                       per run: start, end, and the other runs of --out that ran at the same time
        code/                                tools/*.py, plot_trajectories.py (DEV), code/convert: the converter
        VERSIONS.txt                         commits of the code (uncommitted changes listed), Python, numpy, scipy
        SHA256SUMS                           every file of the archive, the logs included
    ThreadSLAM_eval_README.md                the README, also next to the zips (shown on the repository's page)
    ThreadSLAM_eval_code_tables.zip          README, code, tables, provenance, versions, checksums, results/runs.csv
    ThreadSLAM_eval_<dataset>.zip            results/<dataset>/ without the logs, and ground_truth/<dataset>/
    ThreadSLAM_eval_<dataset>_logs.zip       results/<dataset>/logs/
Every zip unpacks into the same ThreadSLAM_eval/ folder: a reviewer takes the parts needed (code_tables + one dataset
recompute that dataset's tables). Zips rather than the folder itself: repositories such as Zenodo take at most 100 files.

Selection: the sequences of DATASETS in --data, and for each the files that run_eval.py writes per method (RUN_FILES,
LOG_FILES). Everything else in --out (old runs such as wheeled1_OLD, scratch files, other datasets) is listed and left
out.
Paths: the absolute paths of this machine are replaced in every file: --out by results, --data by ground_truth, this
repository by ThreadSlam, the home folder by ~. Leftovers of the home folder, the user name and the host name are
reported. Modification times are kept: check_eval.py compares those of a trajectory and of its run record.
Check: check_eval.py runs on --out and on the archive; the zips are written only if both give the same metrics.

Run it with the CyberCortex.AI venv (numpy, scipy):
    source /home/sorin/dev/src/CyberCortex.AI/venv/bin/activate
    python tools/make_archive.py /path/to/folder
"""

import argparse
import collections
import csv
import getpass
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import check_eval as ce         # same folder; exits when numpy / scipy are missing

REPO = Path(__file__).resolve().parents[1]
NAME = "ThreadSLAM_eval"
PAPER = "ThreadSLAM: Real-Time RGB-D-Inertial SLAM for Legged, Wheeled and Aerial Robots"
ROBOTS_DATA_URL = ""        # the Zenodo record of the robot recordings; while empty, the README says TODO
DATASETS = ("vcu_rvi", "rover", "robots")                       # the datasets of the paper (TUM RGB-D is not in it)
METHODS = {"ThreadSlam": "ThreadSLAM", "vinsrgbd": "VINS-RGBD", "orbslam3": "ORB-SLAM3", "rtabmap": "RTAB-Map",
           "okvis2": "OKVIS2", "openvins": "OpenVINS"}          # names in the README
RUN_FILES = ("{m}_trajectory_{s}.txt", "{m}" + ce.LC_SUFFIX + "_trajectory_{s}.txt", "{m}_timing_{s}.csv",
             "confs/{m}_{s}.conf", "runs/{m}_{s}.json")         # run_eval.py's outputs of method m on sequence s
LOG_FILES = ("logs/{m}_{s}.log", "logs/{m}_{s}.console.txt", "logs/{m}_{s}.crash.txt")
DEV_CODE = (REPO.parent / "CyC_GraphSense_DEV" / "tools" / "eval" / "plot_trajectories.py",)   # the trajectories figure
CONVERT_TOOLS = ("cyc_convert.py", "convert_all.sh", "common.sh", "download_vcu_rvi.sh", "download_rover.sh")  # <data>/../tools
PROVENANCE_COLS = ["dataset", "sequence", "method", "status", "exit_reason", "start", "end", "wall_s", "duration_s",
                   "frames", "frames_with_pose", "overlapping_runs", "overlapped_with"]
TIME_FMT = "%Y-%m-%d %H:%M:%S"                                  # "time" of the run records: the end of the run
THREADS = "4"                                                   # numpy / BLAS threads of check_eval.py


# ------------------------------------------------------------------------------------------------ copying
class Rewriter:
    """Copies files with the absolute paths of this machine replaced: whole paths only (not /home/user2 for /home/user),
    the longest first, so that a folder inside another gets its own name."""

    def __init__(self, pairs):
        self.names = {}
        for path, name in pairs:
            for form in (str(path.absolute()), str(path.resolve())):
                self.names.setdefault(form.rstrip("/").encode(), name.encode())
        keys = sorted(self.names, key=len, reverse=True)
        self.pattern = re.compile(b"(?:" + b"|".join(re.escape(k) for k in keys) + rb")(?![\w.\-])")
        self.replaced = 0

    def copy(self, src, dst):
        data = src.read_bytes()
        if b"\0" not in data[:8192]:                            # text
            data, n = self.pattern.subn(lambda m: self.names[m.group(0)], data)
            self.replaced += n
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        shutil.copystat(src, dst)                               # modification time
        return len(data)


def select_runs(out_dir, names):
    """{(method, sequence): files} of the runs in out_dir of the sequences in names (paths relative to out_dir), and
    the other files of out_dir."""
    methods = sorted(m for m in ce.methods_in(out_dir, names) if not m.endswith(ce.LC_SUFFIX))
    runs = {}
    for s in sorted(names):
        for m in methods:
            files = [f.format(m=m, s=s) for f in RUN_FILES + LOG_FILES]
            files = [f for f in files if (out_dir / f).is_file()]
            if files:
                runs[(m, s)] = files
    taken = {f for files in runs.values() for f in files}
    left = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*")
                  if p.is_file() and p.relative_to(out_dir).as_posix() not in taken)
    return runs, left


def trajectory_problem(path):
    """Why a TUM trajectory is not the output of one run (None if it is): a line without 8 fields, or a timestamp
    before the previous one (two runs writing the same file)."""
    prev = None
    with open(path, "rb") as f:
        for i, line in enumerate(f, 1):
            fields = line.split()
            if not fields or fields[0].startswith(b"#"):
                continue
            if len(fields) != 8:
                return f"line {i} has {len(fields)} fields"
            try:
                t = float(fields[0])
            except ValueError:
                return f"line {i}: timestamp {fields[0].decode(errors='replace')!r}"
            if prev is not None and t < prev:
                return f"line {i}: timestamp {t:.3f} after {prev:.3f}"
            prev = t
    return None


def sequence_files(seq):
    """Files of a converted sequence (paths relative to its folder) that check_eval.py reads, and its calibration
    files. The recording itself is left out."""
    meta = seq.meta
    conf = meta.get("cyc_conf") or {}
    files = ["sequence.json", ce.ANCHORS_FILE]
    if "ground_truth" in meta and meta["ground_truth"] is None:
        # No-ground-truth mode: the camera stamps give the coverage (check_eval.camera_stamps)
        cam = conf.get("CameraFront.CalibrationFile")
        files.append(f"{Path(cam).parent.name if cam else 'datastream_1'}/data_descriptor.csv")
    else:
        gt = meta.get("ground_truth") or {}
        files += [gt.get("file") or "groundtruth.txt"] + ([gt["body_file"]] if gt.get("body_file") else [])
    files += [f"{Path(v).parent.name}/{Path(v).name}" for v in conf.values() if isinstance(v, str) and v.endswith(".cal")]
    return [f for f in dict.fromkeys(files) if (seq.dir / f).is_file()]


# ------------------------------------------------------------------------------------------------ run records
def run_records(out_root):
    """Every run record of out_root (all datasets), as run_eval.py's write_summary reads them."""
    rows = []
    for p in sorted(out_root.glob("*/runs/*.json")):
        try:
            rows.append(json.loads(p.read_text()))
        except (OSError, ValueError) as e:
            print(f"  warning: {p}: {e}")
    return rows


def span(r):
    """(start, end) of a run: its record is written when it ends."""
    try:
        end = datetime.strptime(r["time"], TIME_FMT)
        return end - timedelta(seconds=float(r.get("wall_s") or 0.0)), end
    except (KeyError, TypeError, ValueError):
        return None


def provenance(rows, all_rows):
    """Per archived run: its start and end, and the runs of all_rows that ran at the same time."""
    key = lambda r: (r.get("dataset"), r.get("sequence"), r.get("method"))
    spans = [(r, span(r)) for r in all_rows]
    out = []
    for r in rows:
        s = span(r)
        other = [] if s is None else sorted("/".join(map(str, key(o))) for o, so in spans
                                            if so and key(o) != key(r) and so[0] < s[1] and s[0] < so[1])
        out.append({**{c: r.get(c, "") for c in PROVENANCE_COLS},
                    "start": s[0].strftime(TIME_FMT) if s else "", "end": s[1].strftime(TIME_FMT) if s else "",
                    "overlapping_runs": len(other), "overlapped_with": "; ".join(other)})
    return out


def write_csv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames or [], list(r)


# ------------------------------------------------------------------------------------------------ tables
def check_eval(script, dataset, out, data, csv_path, cwd):
    """check_eval.py's printout of one dataset; its metrics go to csv_path."""
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, THREADS)
    p = subprocess.run([sys.executable, str(script), dataset, "--out", str(out), "--data", str(data),
                        "--csv", str(csv_path)], cwd=cwd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"check_eval.py {dataset} --out {out} failed (exit {p.returncode}):\n{p.stderr[-3000:]}")
    return p.stdout


def compare_metrics(a, b):
    """Differences between two metrics CSVs of check_eval.py."""
    key = lambda r: (r["dataset"], r["sequence"], r["method"])
    da = {key(r): r for r in read_csv(a)[1]}
    db = {key(r): r for r in read_csv(b)[1]}
    diffs = [f"{'/'.join(k)}: only in {'--out' if k in da else 'the archive'}" for k in sorted(set(da) ^ set(db))]
    for k in sorted(set(da) & set(db)):
        diffs += [f"{'/'.join(k)} {c}: {da[k][c]!r} (--out) vs {db[k].get(c)!r} (archive)"
                  for c in da[k] if da[k][c] != db[k].get(c)]
    return diffs


# ------------------------------------------------------------------------------------------------ versions, README
def git_lines(repo, with_url, only=None):
    """Commit and uncommitted changes of repo; with only (paths in repo), the archived files of a repository that
    lends just those: its other changes are left out."""
    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.rstrip()   # porcelain: keep " M"
    if not (repo / ".git").exists():
        return [f"{repo.name}: not found"]
    url = git("remote", "get-url", "origin") if with_url else ""
    lines = [f"{repo.name}: commit {git('log', '-1', '--format=%H (%cd)', '--date=iso')}" + (f"  {url}" if url else "")
             + (f"  (archived from it: {', '.join(sorted(only))})" if only else "")]
    dirty = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()]
    if only:
        dirty = [d for d in dirty if d in only]
    if dirty:
        lines.append(f"  uncommitted changes in {len(dirty)} files:")
        lines += [f"    {d}" for d in dirty]
    return lines


def versions():
    import scipy
    lines = git_lines(REPO, True)
    if DEV_CODE[0].exists():
        dev = DEV_CODE[0].parents[2]
        lines += git_lines(dev, False, {p.relative_to(dev).as_posix() for p in DEV_CODE})
    lines.append(f"Python {sys.version.split()[0]}, numpy {ce.np.__version__}, scipy {scipy.__version__}")
    return "\n".join(lines) + "\n"


README = """\
# ThreadSLAM: evaluation results

Evaluation data of the paper *{paper}*: the trajectories that ThreadSLAM and the baselines estimated on every sequence
of the paper, the records and logs of these runs, the ground truth they are compared with, and the code that computes
the tables of the paper from them.{code_url}

Archive made on {date}.

## Download

The archive is split so that each part can be downloaded alone. Every zip unpacks into the same `{name}/` folder:
unzip the parts you need in one place.

| File | Content |
|---|---|
| `{name}_code_tables.zip` | this README, the code, the tables computed from the archive (`tables/`), `provenance.csv`, `VERSIONS.txt`, `SHA256SUMS`, `results/runs.csv` |
| `{name}_<dataset>.zip` | one dataset: the trajectories, timing, configurations and run records (`results/<dataset>/`) and the ground truth (`ground_truth/<dataset>/`) |
| `{name}_<dataset>_logs.zip` | the logs of that dataset's runs (`results/<dataset>/logs/`) |

Datasets: {dataset_list}. `{name}_code_tables.zip` and `{name}_<dataset>.zip` are enough to recompute the tables of
that dataset. `SHA256SUMS` lists the checksum of every file; `sha256sum -c --ignore-missing SHA256SUMS` checks the parts
unzipped.

## Datasets and methods

| Dataset | Folder | Sequences | Runs | Ground truth (`ground_truth/<dataset>/<sequence>/`) |
|---|---|---|---|---|
{dataset_rows}

Methods (file prefix): {methods}.
Every run replayed the recording in real time on one laptop (Intel Core i9-12900H, 16 GB RAM), so that a method
slower than the camera drops frames (Section *Baselines and Protocol* of the paper).

## Files

| Path | Content |
|---|---|
| `results/<dataset>/<method>_trajectory_<sequence>.txt` | causal trajectory: the pose the method published for each frame while the sequence ran. TUM format, one pose per line: `timestamp tx ty tz qx qy qz qw` (s, m), pose of the body frame in the method's world frame |
| `results/<dataset>/<method>_LC_trajectory_<sequence>.txt` | loop-closure (LC) trajectory, written at the end of the sequence, with the corrections of the later loop closures applied to the earlier poses (ThreadSLAM, VINS-RGBD, ORB-SLAM3, OKVIS2). Same format |
| `results/<dataset>/<method>_timing_<sequence>.csv` | per frame: `timestamp_ms`, processing time `track_ms`, the method's tracking state (ThreadSLAM: 2 tracking, 3 lost for less than 1 s, 4 lost for more than 1 s, -1 no pose published for the image), `pose_valid` (1: a pose was published) |
| `results/<dataset>/confs/<method>_<sequence>.conf` | the CyberCortex.AI configuration that was run |
| `results/<dataset>/runs/<method>_<sequence>.json` | run record: status, exit code, wall time, frames, poses, processing time |
| `results/<dataset>/logs/<method>_<sequence>.log` | log of the run (log zips); `.console.txt`: first and last console lines; `.crash.txt`: backtrace of every thread after a crash |
| `results/runs.csv` | the run records, one row per run |
| `ground_truth/<dataset>/<sequence>/sequence.json` | the converted recording: duration, rates, clock, ground-truth notes, the calibration files used |
| `ground_truth/<dataset>/<sequence>/datastream_*/calibration.cal` | camera and IMU calibration given to every method |
| `tables/<dataset>.txt`, `.csv` | the tables printed by `code/check_eval.py` on this archive, and its metrics, one row per run |
| `provenance.csv` | per run: start and end time, and the other runs of the evaluation that ran at the same time (replays started outside the evaluation scripts are not known) |
| `code/` | `run_eval.py` (runs every method on every sequence), `check_eval.py` (metrics and rankings), `measure_loop.py` (loop anchors of the robot recordings), `plot_trajectories.py` (trajectories figure), `make_sequence_json.py` (`sequence.json` of the robot recordings), `make_archive.py` (builds this archive); `code/convert/`: the conversion of VCU-RVI and ROVER to the CyberCortex.AI format that made the archived sequences; `dataset2cybercortex.py`: the converter of the code repository, written after these sequences were converted |
| `VERSIONS.txt` | commits of the code, Python, numpy and scipy versions |

Run status: `ok`; `crash(<signal>)`; `exit(<code>)`; `timeout`; `interrupted`; `no_poses`.

## Recomputing the tables

Python 3 with numpy and scipy (matplotlib for the figure), in the `{name}` folder:

    python code/check_eval.py vcu_rvi --out results --data ground_truth
    python code/check_eval.py rover --out results --data ground_truth
    python code/check_eval.py robots --out results --data ground_truth

`--csv <file>` also writes the metrics, as in `tables/`. The `<method>_LC` rows are the LC trajectories; causal and LC
trajectories are ranked separately.

| In the paper | Source |
|---|---|
| ATE on the VCU-RVI sequences | `check_eval.py vcu_rvi`, column ATE |
| Median ATE per sequence category | `tables/vcu_rvi.csv`, `ate_rmse`; category: the sequence name without its number, the corridor-manual and corridor-bumper sequences counted as corridor; a run with a `failure` counts as infinite |
| ATE on ROVER | `check_eval.py rover`, column ATE |
| Loop drift on the robot sequences | `check_eval.py robots`, column drift |
| ThreadSLAM on the robots | over all the images of the sequences of each robot (`results/robots/ThreadSlam_timing_<sequence>.csv`): mean and 95th percentile of `track_ms`, share of the rows with `pose_valid` 1, and map losses = runs of `tracking_state` 4 (tracking lost for more than 1 s); loop closures: the lines with `LOOP CLOSURE:` in `results/robots/logs/ThreadSlam_<sequence>.log` |
| Per-frame processing time | `tables/vcu_rvi.csv`: median over the VCU-RVI sequences of `ms_mean` and `ms_p95` |
| Estimated trajectories (figure) | `python code/plot_trajectories.py --out results --data ground_truth -o trajectories.png` |

## Third-party data

The ground truth of the VCU-RVI and ROVER sequences in `ground_truth/` comes from these datasets: `groundtruth.txt` as
published by their authors and, for VCU-RVI, `groundtruth_body.txt`, the same trajectory moved to the body frame. The
`calibration.cal` files are derived from the calibration of the datasets. These files are included only so that the
tables of the paper can be recomputed from this archive; they remain the work of the authors of the datasets. Get the
recordings from the authors' pages, and cite the datasets when you use them:

- VCU-RVI, <https://vcu-rvi-dataset.github.io>: H. Zhang, L. Jin and C. Ye, "The VCU-RVI Benchmark: Evaluating Visual
  Inertial Odometry for Indoor Navigation Applications with an RGB-D Camera", in *Proc. IEEE/RSJ International
  Conference on Intelligent Robots and Systems (IROS)*, 2020.
- ROVER, <https://iis-esslingen.github.io/rover>: F. Schmidt, J. Daubermann, M. Mitschke, C. Blessing, S. Meyer,
  M. Enzweiler and A. Valada, "ROVER: A Multiseason Dataset for Visual SLAM", *IEEE Transactions on Robotics*,
  vol. 41, pp. 4005-4022, 2025, doi:10.1109/TRO.2025.3577026.

## Notes

- The recordings themselves (images, depth, IMU) are not in this archive. VCU-RVI and ROVER are public (see
  *Third-party data*); `code/convert/` converts them to the format the runs read. The robot recordings are published
  in their own record: {robots_data}.{exit_crashes}
- The absolute paths of the evaluation computer, in the configurations, logs, run records and code, are replaced by
  `results`, `ground_truth`, `ThreadSlam` (the code repository) and `~` (the home folder).
"""

GT_TEXT = {
    "vcu_rvi": "motion capture: `groundtruth.txt` as published (IMU frame); `groundtruth_body.txt`, the same for the "
               "body frame that every method publishes, which the ATE uses",
    "rover": "total station: `groundtruth.txt`, the prism positions as published (quaternion fields 0); the estimate is "
             "moved to the prism by the lever arm `gt_point_in_body_m` of `sequence.json`",
    "robots": "none. `loop_anchors.json`: frame pairs at least 20 s apart that see the same place, with their relative "
              "pose measured from the RGB-D images alone (`code/measure_loop.py`); a method's loop drift is its error "
              "on these pairs. `datastream_1/data_descriptor.csv`: the camera timestamps, for the coverage",
}
DATASET_NAMES = {"vcu_rvi": "VCU-RVI", "rover": "ROVER", "robots": "Our robot recordings"}


def readme(counts, records):
    rows = [f"| {DATASET_NAMES.get(d, d)} | `{d}` | {n_seq} | {n_run} | {GT_TEXT.get(d, '')} |"
            for d, (n_seq, n_run) in counts.items()]
    methods = sorted({r["method"] for r in records}, key=lambda m: (m != ce.FIRST_METHOD, m.lower()))
    crashed = [r for r in records if str(r.get("status", "")).startswith("crash") and r.get("exit_reason") == "replay_end"]
    exit_crashes = ""
    if crashed:
        runs = ", ".join(f"{METHODS.get(r['method'], r['method'])} on {r['sequence']}" for r in crashed)
        exit_crashes = (f"\n- Crashed at exit, after the end of the replay, with complete outputs: {runs}. "
                        "`check_eval.py` ranks them as failures, since their status is not `ok`.")
    url = subprocess.run(["git", "-C", str(REPO), "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    return README.format(
        paper=PAPER, name=NAME, date=time.strftime("%Y-%m-%d"),
        code_url=f"\n\nCode of ThreadSLAM and of the baseline wrappers: {url}" if url else "",
        dataset_list=", ".join(f"`{d}`" for d, (_, n_run) in counts.items() if n_run), dataset_rows="\n".join(rows),
        methods=", ".join(f"{METHODS.get(m, m)} (`{m}`)" for m in methods), exit_crashes=exit_crashes,
        robots_data=f"<{ROBOTS_DATA_URL}>" if ROBOTS_DATA_URL else
                    "**TODO**: link to the Zenodo record of the robot recordings (not created yet)")


# ------------------------------------------------------------------------------------------------ checks, zips
def scan(root, needles):
    """SHA256SUMS lines of every file under root, and the files holding one of needles."""
    sums, hits = [], collections.Counter()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        rel = p.relative_to(root).as_posix()
        data = p.read_bytes()
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
        for n in needles:
            if n and data.count(n):
                hits[(rel, n.decode())] += data.count(n)
    return sums, hits


def write_zip(path, root, files):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(root / f, f"{NAME}/{f}")
    return path.stat().st_size


def size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dest", type=Path, help=f"folder for {NAME}/ and the zips")
    ap.add_argument("--out", type=Path, default=REPO / "logs" / "eval", help="run_eval.py's output folder")
    ap.add_argument("--data", type=Path, default=ce.DEFAULT_DATA, help=f"converted datablocks (default {ce.DEFAULT_DATA})")
    args = ap.parse_args()

    root = args.dest / NAME
    if any(args.dest.glob(f"{NAME}*")):
        sys.exit(f"{args.dest} already holds {NAME}*: remove it first")
    if not args.out.is_dir():
        sys.exit(f"no results in {args.out}")
    rw = Rewriter([(args.out, "results"), (args.data, "ground_truth"), (REPO, "ThreadSlam"), (Path.home(), "~")])
    seqs = [s for s in ce.discover_sequences(args.data) if s.dataset in DATASETS]

    # Runs: every trajectory must be readable before anything is written
    print(f"results from {args.out}")
    selected, problems = {}, []
    for ds in DATASETS:
        ds_seqs = {s.name: s for s in seqs if s.dataset == ds}
        selected[ds] = (ds_seqs, *select_runs(args.out / ds, set(ds_seqs)))
        problems += [f"{ds}/{f}: {why}" for files in selected[ds][1].values() for f in files
                     if "_trajectory_" in f and (why := trajectory_problem(args.out / ds / f))]
    if problems:
        sys.exit("trajectories that check_eval.py cannot evaluate: rerun these runs (nothing written)\n  " + "\n  ".join(problems))
    archived, counts, gt_seqs = set(), {}, []
    for ds in DATASETS:
        ds_seqs, runs, left = selected[ds]
        nbytes = sum(rw.copy(args.out / ds / f, root / "results" / ds / f) for files in runs.values() for f in files)
        archived |= {(ds, s, m) for m, s in runs}
        names = sorted({s for _, s in runs})
        gt_seqs += [ds_seqs[n] for n in names]
        counts[ds] = (len(names), len(runs))
        print(f"  {ds}: {len(names)} sequences, {len({m for m, _ in runs})} methods, {len(runs)} runs "
              f"({sum(map(len, runs.values()))} files, {size(nbytes)})")
        if left:
            print(f"    left out ({len(left)}): " + ", ".join(left[:12]) + (" ..." if len(left) > 12 else ""))
    others = sorted(p.name + ("/" if p.is_dir() else "") for p in args.out.iterdir()
                    if p.name not in DATASETS and p.name != "runs.csv")
    if others:
        print(f"  not archived: {', '.join(others)}")

    all_records = run_records(args.out)
    records = sorted((r for r in all_records if (r.get("dataset"), r.get("sequence"), r.get("method")) in archived),
                     key=lambda r: (DATASETS.index(r["dataset"]), r["sequence"], r["method"]))
    if not (args.out / "runs.csv").exists():
        sys.exit(f"no {args.out / 'runs.csv'}")
    write_csv(root / "results" / "runs.csv", read_csv(args.out / "runs.csv")[0], records)
    prov = provenance(records, all_records)
    write_csv(root / "provenance.csv", PROVENANCE_COLS, prov)
    print(f"  provenance: {sum(1 for p in prov if p['overlapping_runs'])} of {len(prov)} runs overlapped other runs")

    # Ground truth, calibration, loop anchors
    n_files = nbytes = 0
    for seq in gt_seqs:
        for f in sequence_files(seq):
            nbytes += rw.copy(seq.dir / f, root / "ground_truth" / seq.dataset / seq.name / f)
            n_files += 1
    print(f"ground truth from {args.data}: {len(gt_seqs)} sequences, {n_files} files ({size(nbytes)})")

    # Code
    code = [(p, root / "code" / p.name) for p in sorted((REPO / "tools").glob("*.py"))]
    code += [(p, root / "code" / p.name) for p in DEV_CODE]
    code += [(args.data.parent / "tools" / n, root / "code" / "convert" / n) for n in CONVERT_TOOLS]
    for src, dst in code:
        if src.is_file():
            rw.copy(src, dst)
        else:
            print(f"  warning: {src} not found")
    print(f"code: {sum(1 for s, _ in code if s.is_file())} files")

    # Tables: check_eval.py on --out and on the archive, which must agree
    (root / "tables").mkdir()
    mismatch = False
    with tempfile.TemporaryDirectory() as tmp:
        for ds in DATASETS:
            if not counts[ds][1]:
                continue
            ref = Path(tmp) / f"{ds}.csv"
            check_eval(Path(ce.__file__).resolve(), ds, args.out.resolve(), args.data.resolve(), ref, REPO)
            text = check_eval(root / "code" / "check_eval.py", ds, "results", "ground_truth", f"tables/{ds}.csv", root)
            (root / "tables" / f"{ds}.txt").write_text(text)
            diffs = compare_metrics(ref, root / "tables" / f"{ds}.csv")
            mismatch |= bool(diffs)
            print(f"tables: {ds}: " + ("same metrics on --out and on the archive" if not diffs else
                                       f"{len(diffs)} differences:\n    " + "\n    ".join(diffs[:20])))

    (root / "VERSIONS.txt").write_text(versions())
    (root / "README.md").write_text(readme(counts, records))
    print(f"paths replaced: {rw.replaced}")

    # Leftovers of this machine, checksums
    needles = [str(Path.home()).encode(), getpass.getuser().encode(), socket.gethostname().encode()]
    sums, hits = scan(root, needles)
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    if hits:
        print(f"left in the archive: " + ", ".join(sorted({n for _, n in hits})) + f" in {len({f for f, _ in hits})} files:")
        for (f, n), c in hits.most_common(10):
            print(f"    {f}: {n} x{c}")
    if mismatch:
        sys.exit(f"the archive does not give the metrics of --out: no zips written ({root} kept)")

    # Zips: code and tables; per dataset its results and ground truth, and its logs
    def part(f):
        p = f.split("/")
        if p[0] in ("results", "ground_truth") and len(p) > 2 and p[1] in DATASETS:
            return f"{p[1]}_logs" if p[0] == "results" and p[2] == "logs" else p[1]
        return "code_tables"
    parts = collections.defaultdict(list)
    for f in [line.split("  ", 1)[1] for line in sums] + ["SHA256SUMS"]:
        parts[part(f)].append(f)
    for key in ["code_tables"] + [k for ds in DATASETS for k in (ds, f"{ds}_logs")]:
        if parts[key]:
            z = args.dest / f"{NAME}_{key}.zip"
            print(f"{z.name}: {len(parts[key])} files, {size(write_zip(z, root, parts[key]))}")
    shutil.copy2(root / "README.md", args.dest / f"{NAME}_README.md")
    print(f"done: {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
