#!/usr/bin/env python3
# Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
# Author: Sorin Mihai Grigorescu
"""
Converts the VCU-RVI and ROVER recordings to the CyberCortex.AI dataset format, which ThreadSLAM and the baselines
replay (run_eval.py) and which check_eval.py evaluates against the ground truth.

Datasets
    vcu_rvi   VCU-RVI benchmark (Zhang, Jin and Ye, IROS 2020), https://vcu-rvi-dataset.github.io
              Input: the ROS bags of its 39 sequences (<name>.bag) and their ground truth (<name>_gt.csv, '-' written
              as '_', e.g. lab-simple1.bag and lab_simple1_gt.csv). Structure Core sensor: 640 x 480 colour images with
              registered depth at 30 Hz, IMU at 100 Hz; motion-capture ground truth of the IMU at 120 Hz.
    rover     ROVER dataset (Schmidt et al., IEEE T-RO 2025), https://iis-esslingen.github.io/rover
              Input: unpacked recordings. Intel RealSense D435i: 640 x 480 colour images with aligned depth at 30 Hz,
              IMU at about 300 Hz; ground truth: the position of a prism on the robot, measured by a total station.
              The ThreadSLAM paper uses the five summer recordings (campus_large, campus_small, garden_large,
              garden_small, park). An archive unpacks into a folder named after its date only (2023-08-18/), and
              garden_small and garden_large were both recorded on 2023-08-18: unpack each archive into a folder named
              after it (garden_small_summer_2023-08-18/2023-08-18/), or give the name with --name.

Output, per sequence, in <out>/<dataset>/<sequence>/ (written as <sequence>.partial/, renamed when complete):
    datablock_descriptor.csv        the datastreams: 1 = RGB-D camera (CameraFront), 8 = IMU (Imu)
    sampling_timestamps_sync.csv    order and timing of the replay
    datastream_1/data_descriptor.csv    timestamp_stop, sampling_time, timestamp_image_0, colour file, depth file
    datastream_1/samples/0/left/<ts>.png    colour image (8-bit, 3 channels)
    datastream_1/samples/0/right/<ts>.png   depth registered to the colour image (16-bit, millimetres, 0 = no depth)
    datastream_1/calibration.cal    camera intrinsics, depth range, camera pose in the body frame
    datastream_8/data_descriptor.csv    timestamp_stop, sampling_time, packet file
    datastream_8/samples/<ts>.csv   IMU packet: timestamp [ms], acc [m/s^2] and gyro [rad/s] in the IMU frame
    datastream_8/calibration.cal    IMU pose in the body frame, IMU noise
    groundtruth.txt                 the ground truth as published
    groundtruth_body.txt            VCU-RVI: ground-truth pose of the body frame B (TUM: t x y z qx qy qz qw)
    sequence.json                   metadata, read by run_eval.py and check_eval.py

Time. Every timestamp is in milliseconds on the dataset's own clock (VCU-RVI: the sensor clock of the bag's message
headers, as in its ground truth; ROVER: Unix time), so the published trajectories and the ground truth share it.
A camera frame keeps its capture time (timestamp_image_0) and is delivered --camera-delay-ms later (timestamp_stop),
as a camera driver delivers it: the IMU samples around its capture time have been delivered by then. The IMU is
delivered in packets of --imu-packet-ms, each at the time of its last sample.

Frames. B is the body frame of the CyberCortex.AI filters (x front, y left, z up), placed at the colour camera: the
camera pose is the fixed optical-to-body rotation (Rotation x = -90, y = 0, z = -90 deg, as in etc/calibration), the
IMU pose is T_B_I = T_B_C * T_C_I from the dataset's camera-IMU calibration. Ground truth:
    VCU-RVI  the pose of the IMU; groundtruth_body.txt holds T_W_B = T_W_I * T_I_B, compared with the published B pose.
    ROVER    the prism position; sequence.json gives the prism in B (gt_point_in_body_m), to which check_eval.py moves
             the estimate. The prism is 0.48 m from the camera.

Calibration. The published calibrations are built in (VCU-RVI: calibration/struct_core_v2.yaml of the dataset; ROVER:
calibration/calib_d435i.yaml of calibration.zip); --calib reads them from a file instead (found automatically next to
the input as well). IMU noise (--imu-noise): 'vins' writes the per-sample values with which ThreadSLAM runs on both
datasets (accelerometer 0.1, gyroscope 0.01, bias random walks 0.001 and 0.0001); 'dataset' writes the dataset's own
values (VCU-RVI: the same; ROVER: the Kalibr noise densities, the quantity ORB-SLAM3, OKVIS2 and OpenVINS expect).

What the conversion corrects, as verified on the published data:
    VCU-RVI  the bag's accelerometer is in g with the sign of the gravity vector (a device at rest reads -1 g along
             its up axis): written as specific force in m/s^2, f = -9.80665 * a. The colour images (encoding 8UC3)
             hold RGB: written as BGR.
    ROVER    colour and depth images are paired by timestamp (they are not taken at the same instants and their
             counts differ); IMU samples on the same millisecond are averaged.
Nothing else is changed. The data keep their published defects (e.g. the gyroscope dropout and the frozen gyroscope
of ROVER campus_large summer). The VCU-RVI ground truth runs about 35 ms ahead of the sensor clock (measured on
lab-simple1 from the gyroscope); it is left as published: check_eval.py --scan-offset estimates the offset.

Requirements: Python 3.8+, numpy, opencv-python; rosbags for VCU-RVI (pip install rosbags, no ROS installation needed);
PyYAML for ROVER with --calib.

Examples:
    python tools/dataset2cybercortex.py vcu_rvi ~/data/vcu_rvi -o ~/data/cyc                 # every bag found
    python tools/dataset2cybercortex.py vcu_rvi ~/data/vcu_rvi -o ~/data/cyc --seqs 'lab-simple*'
    python tools/dataset2cybercortex.py vcu_rvi lab-simple1.bag --gt lab_simple1_gt.csv -o ~/data/cyc
    python tools/dataset2cybercortex.py rover ~/data/rover/garden_small_summer_2023-08-18 -o ~/data/cyc
    python tools/dataset2cybercortex.py rover ~/data/rover/2023-07-20 --name campus_large_summer_2023-07-20 -o ~/data/cyc
    python tools/dataset2cybercortex.py rover ~/data/rover -o ~/data/cyc --dry-run       # what would be converted
Then:
    python tools/run_eval.py vcu_rvi --data ~/data/cyc
    python tools/check_eval.py vcu_rvi --data ~/data/cyc
"""

import argparse
import fnmatch
import json
import math
import os
import re
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("numpy and OpenCV are needed: pip install numpy opencv-python")

FORMAT_VERSION = 1
G0 = 9.80665                                                    # standard gravity [m/s^2]: the unit g

CAM_ID, IMU_ID = 1, 8                                           # filter IDs of the datablocks in etc/datablocks
CAM_NAME, IMU_NAME = "CameraFront", "Imu"
CAM_TYPE, IMU_TYPE = "855623313521569161", "16065294468793212932"   # CyC_RGBDCAMERA / CyC_IMU filter types, as
CAM_OUTPUT, IMU_OUTPUT = 4, 7                                       # written by the recorder (CyC_IMAGE, CyC_IMU)
OPTICAL_TO_BODY_DEG = (-90.0, 0.0, -90.0)                       # Rotation x, y, z of the camera pose: C (x right,
                                                                # y down, z front) -> B (x front, y left, z up)
VINS_NOISE = {"acc_noise_stddev": 0.1, "gyro_noise_stddev": 0.01,
              "acc_noise_randwalk": 0.001, "gyro_noise_randwalk": 0.0001}
ACC_RANGE = (8.0, 11.5)                                         # plausible median |acc| [m/s^2] of a recording

# ------------------------------------------------------------------------------------------------ dataset facts
# VCU-RVI: calibration/struct_core_v2.yaml of the dataset (Google Drive folder linked from vcu-rvi-dataset.github.io)
VCU_SEQUENCES = (
    "lab-simple1", "lab-simple2", "lab-simple3", "lab-motion1", "lab-motion2", "lab-motion3", "lab-motion4",
    "lab-motion5", "lab-motion6", "lab-light1", "lab-light2", "lab-light3", "lab-light4", "lab-light5", "lab-light6",
    "lab-dynamic1", "lab-dynamic2", "lab-dynamic3", "lab-dynamic4", "lab-dynamic5", "corridor1", "corridor2",
    "corridor3", "corridor4", "hall1", "hall2", "hall3", "lab-manual1", "lab-manual2", "lab-manual3", "lab-bumper1",
    "lab-bumper2", "lab-bumper3", "lab-bumper4", "lab-bumper5", "corridor-manual1", "corridor-manual2",
    "corridor-bumper1", "corridor-bumper2")
VCU_TOPICS = {"color": "/cam0/color", "depth": "/cam0/depth", "imu": "/imu"}
VCU_CALIB = {
    "file": "struct_core_v2.yaml",
    "width": 640, "height": 480,
    "fx": 459.357, "fy": 459.764, "cx": 332.695, "cy": 258.998,
    "dist": [0.0, 0.0, 0.0, 0.0, 0.0],                          # k1 k2 p1 p2 k3: the images are undistorted
    "T_I_C": [[0.00193013, -0.999997, 0.00115338, -0.00817048],    # body_T_cam0: camera -> IMU (body of VINS)
              [-0.999996, -0.0019327, -0.00223606, 0.015075],
              [0.00223829, -0.00114906, -0.999997, -0.0110795],
              [0.0, 0.0, 0.0, 1.0]],
    "noise": {"acc_noise_stddev": 0.1, "gyro_noise_stddev": 0.01,     # acc_n, gyr_n, acc_w, gyr_w
              "acc_noise_randwalk": 0.001, "gyro_noise_randwalk": 0.0001},
    "baseline": 0.05, "range": (0.3, 10.0),
}
VCU_ACC_TO_SI = -G0             # bag acc [g, gravity-vector sign] -> specific force [m/s^2] (checked against the mocap)
VCU_8UC3_ORDER = "rgb"          # channel order of the 8UC3 colour images (checked on lab-simple1)

# ROVER: calibration/calib_d435i.yaml of calibration.zip (https://fdm.hs-esslingen.de/schmidt2025rover). "A-To-B" is
# the transform of a point from frame A to frame B (Cam-To-Prism = T_P_C), which the other files of the archive confirm
ROVER_CALIB = {
    "file": "calib_d435i.yaml",
    "width": 640, "height": 480,
    "intrinsics": [596.1950425915236, 593.1411835433107, 327.0463454538411, 245.16142133264628],
    "distortion_model": "radtan",
    "distortion_coeffs": [0.07561607662577634, -0.2088729975389971, -0.0023347441072184756, 0.004010356017731083],
    "Cam-To-Prism": [[-0.01380329, -0.00268973, 0.99990111, 0.39264867],
                     [-0.99970536, 0.02000557, -0.01374677, 0.18976477],
                     [-0.01996661, -0.99979625, -0.00296508, -0.20649762],
                     [0.0, 0.0, 0.0, 1.0]],
    "IMU-To-Cam": [[0.99977066, 0.02128413, -0.00237184, 0.02272122],
                   [-0.02128116, 0.99977272, 0.00127132, -0.01077693],
                   [0.00239836, -0.00122055, 0.99999638, -0.03195472],
                   [0.0, 0.0, 0.0, 1.0]],
    "IMU_Intrinsics": {"noise_gyro": 0.0010662953470339657, "noise_acc": 0.012204288735250874,
                       "walk_gyro": 5.776283991470186e-05, "walk_acc": 0.0005354903138724063},
    "baseline": 0.05, "range": (0.2, 10.0),                    # D435i: 50 mm stereo baseline, 0.2 - 10 m
}
# The recordings, named as on huggingface.co/datasets/iis-esslingen/ROVER; the download server leaves out the
# condition (garden_small_2023-08-18.zip)
ROVER_RECORDINGS = (
    "campus_large_summer_2023-07-20", "campus_large_autumn_2023-11-07", "campus_large_winter_2024-01-27",
    "campus_large_spring_2024-04-14", "campus_large_day_2024-09-25", "campus_large_dusk_2024-09-24_2",
    "campus_large_night_2024-09-24_3", "campus_large_night-light_2024-09-24_4",
    "campus_small_summer_2023-09-11", "campus_small_autumn_2023-11-23", "campus_small_winter_2024-02-19",
    "campus_small_spring_2024-04-14", "campus_small_day_2024-05-07", "campus_small_dusk_2024-05-08_1",
    "campus_small_night_2024-05-08_2", "campus_small_night-light_2024-05-24_1",
    "garden_large_summer_2023-08-18", "garden_large_autumn_2023-12-21", "garden_large_winter_2024-01-13",
    "garden_large_spring_2024-04-11", "garden_large_day_2024-05-29_1", "garden_large_dusk_2024-05-29_2",
    "garden_large_night_2024-05-30_1", "garden_large_night-light_2024-05-30_2",
    "garden_small_summer_2023-08-18", "garden_small_autumn_2023-09-15", "garden_small_winter_2024-01-13",
    "garden_small_spring_2024-04-11", "garden_small_day_2024-05-29_1", "garden_small_dusk_2024-05-29_2",
    "garden_small_night_2024-05-29_3", "garden_small_night-light_2024-05-29_4",
    "park_summer_2023-07-31", "park_autumn_2023-11-07", "park_spring_2024-04-14", "park_day_2024-05-08",
    "park_dusk_2024-05-13_1", "park_night_2024-05-13_2", "park_night-light_2024-05-24_2")
ROVER_CONDITION_RE = re.compile(r"_(summer|autumn|winter|spring|day|dusk|night|night-light)_")
ROVER_CAMERA_DIR = "realsense_D435i"
ROVER_GT_FILES = ("groundtruth.txt", "ground_truth.txt")


# ------------------------------------------------------------------------------------------------ geometry
def rot_zyx(x, y, z):
    """R = Rz(z) Ry(y) Rx(x) [rad], as CPose::euler2R_ZYX, which reads the Rotation of a .cal file."""
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def euler_zyx(R):
    """(x, y, z) [rad] with rot_zyx(x, y, z) == R, also in gimbal lock."""
    c = math.hypot(R[2, 1], R[2, 2])
    if c > 1e-9:
        angles = (math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], c), math.atan2(R[1, 0], R[0, 0]))
    else:                                                       # y = +-90 deg: only x -+ z is defined
        angles = (0.0, math.copysign(math.pi / 2, -R[2, 0]), math.atan2(-R[0, 1], R[1, 1]))
    if np.abs(rot_zyx(*angles) - R).max() > 1e-9:
        raise ValueError("Euler angles do not reproduce the rotation")
    return angles


def orthonormal(R):
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def rigid(T):
    """4x4 rigid transform with an exactly orthonormal rotation (the published matrices are rounded)."""
    T = np.array(T, float)
    if T.shape != (4, 4):
        raise ValueError(f"not a 4x4 matrix: {T.shape}")
    if np.abs(T[:3, :3] @ T[:3, :3].T - np.eye(3)).max() > 1e-3:
        raise ValueError("not a rotation")
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = orthonormal(T[:3, :3]), T[:3, 3]
    return out


def inv(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def quat_to_rot(q):
    """(N, 4) x y z w -> (N, 3, 3)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def rot_to_quat(R):
    """(N, 3, 3) -> (N, 4) x y z w, w >= 0."""
    out = np.empty((len(R), 4))
    for k, m in enumerate(R):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0:
            s = 2 * math.sqrt(tr + 1)
            q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4)
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2 * math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
            q = (s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
        elif m[1, 1] > m[2, 2]:
            s = 2 * math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
            q = ((m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
        else:
            s = 2 * math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
            q = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s)
        out[k] = q if q[3] >= 0 else tuple(-v for v in q)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


T_B_C = np.eye(4)
T_B_C[:3, :3] = rot_zyx(*np.deg2rad(OPTICAL_TO_BODY_DEG))


# ------------------------------------------------------------------------------------------------ calibration
@dataclass
class Calibration:
    sensor: str
    source: str                 # built-in values or the file they were read from
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: list                  # k1 k2 p1 p2 k3 (OpenCV order)
    T_B_I: np.ndarray
    baseline: float
    depth_range: tuple
    noise: dict                 # written to the IMU .cal
    noise_kind: str
    dataset_noise: dict
    prism_B: np.ndarray = None  # ROVER: ground-truth prism in B [m]
    T_I_B: np.ndarray = field(init=False)

    def __post_init__(self):
        self.T_I_B = inv(self.T_B_I)


def find_upwards(start, names, levels=4):
    """First file named one of names in start, its parents, or their calibration/ folders."""
    d = Path(start)
    for _ in range(levels + 1):
        for name in names:
            for p in (d / name, d / "calibration" / name):
                if p.is_file():
                    return p
        if d.parent == d:
            break
        d = d.parent
    return None


def vcu_calibration(path, noise_kind, depth_range):
    c = dict(VCU_CALIB)
    source = "built-in (VCU-RVI calibration/struct_core_v2.yaml)"
    if path is not None:
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            sys.exit(f"cannot read the calibration {path}")
        proj, dist = fs.getNode("projection_parameters"), fs.getNode("distortion_parameters")
        c.update(width=int(fs.getNode("image_width").real()), height=int(fs.getNode("image_height").real()),
                 fx=proj.getNode("fx").real(), fy=proj.getNode("fy").real(),
                 cx=proj.getNode("cx").real(), cy=proj.getNode("cy").real(),
                 dist=[dist.getNode(k).real() for k in ("k1", "k2", "p1", "p2")] + [0.0],
                 T_I_C=fs.getNode("body_T_cam0").mat(),
                 noise={"acc_noise_stddev": fs.getNode("acc_n").real(), "gyro_noise_stddev": fs.getNode("gyr_n").real(),
                        "acc_noise_randwalk": fs.getNode("acc_w").real(), "gyro_noise_randwalk": fs.getNode("gyr_w").real()})
        fs.release()
        if c["T_I_C"] is None:
            sys.exit(f"{path}: no body_T_cam0")
        source = str(path)
    T_B_I = T_B_C @ inv(rigid(c["T_I_C"]))
    noise = dict(VINS_NOISE) if noise_kind == "vins" else dict(c["noise"])
    return Calibration("Occipital Structure Core (VCU-RVI)", source, c["width"], c["height"], c["fx"], c["fy"],
                       c["cx"], c["cy"], list(c["dist"]), T_B_I, c["baseline"], depth_range or c["range"], noise,
                       noise_kind, dict(c["noise"]))


def rover_calibration(path, noise_kind, depth_range):
    c = dict(ROVER_CALIB)
    source = "built-in (ROVER calibration.zip: calibration/calib_d435i.yaml)"
    if path is not None:
        try:
            import yaml
        except ImportError:
            sys.exit("--calib for ROVER needs PyYAML: pip install pyyaml")
        with open(path, encoding="utf-8") as f:
            y = yaml.safe_load(f)
        try:
            ci = y["Cam_Intrinsics"]
            c.update({"intrinsics": ci["intrinsics"], "distortion_model": ci["distortion_model"],
                      "distortion_coeffs": ci["distortion_coeffs"], "Cam-To-Prism": y["Cam-To-Prism"],
                      "IMU-To-Cam": y["IMU-To-Cam"], "IMU_Intrinsics": y["IMU_Intrinsics"]})
        except (KeyError, TypeError) as e:
            sys.exit(f"{path}: not a ROVER D435i calibration (missing {e})")
        source = str(path)
    if c["distortion_model"] != "radtan" or len(c["distortion_coeffs"]) != 4:
        sys.exit(f"unsupported distortion model {c['distortion_model']} ({len(c['distortion_coeffs'])} coefficients)")
    fx, fy, cx, cy = c["intrinsics"]
    T_C_I = rigid(c["IMU-To-Cam"])
    T_P_C = rigid(c["Cam-To-Prism"])
    prism_C = inv(T_P_C)[:3, 3]
    prism_B = T_B_C[:3, :3] @ prism_C + T_B_C[:3, 3]
    imu = c["IMU_Intrinsics"]
    dataset_noise = {"acc_noise_stddev": imu["noise_acc"], "gyro_noise_stddev": imu["noise_gyro"],
                     "acc_noise_randwalk": imu["walk_acc"], "gyro_noise_randwalk": imu["walk_gyro"]}
    noise = dict(VINS_NOISE) if noise_kind == "vins" else dict(dataset_noise)
    return Calibration("Intel RealSense D435i (ROVER)", source, c["width"], c["height"], fx, fy, cx, cy,
                       list(c["distortion_coeffs"]) + [0.0], T_B_C @ T_C_I, c["baseline"], depth_range or c["range"],
                       noise, noise_kind, dataset_noise, prism_B)


def cfg(v):
    """A float as libconfig reads it as a float (with a '.' or an exponent)."""
    return repr(float(v))


def camera_cal_text(c):
    x, y, z = OPTICAL_TO_BODY_DEG
    left = "\n".join([
        f"    focal_length_x      = {cfg(c.fx)};", f"    focal_length_y      = {cfg(c.fy)};",
        f"    optical_center_x    = {cfg(c.cx)};", f"    optical_center_y    = {cfg(c.cy)};",
        "    pixel_size_x        = 4.5e-06;", "    pixel_size_y        = 4.5e-06;"]
        + [f"    dist_coeff_{k}        = {cfg(d)};" for k, d in enumerate(c.dist)])
    return f"""// {c.sensor}: colour camera with registered depth
// Written by tools/dataset2cybercortex.py from {c.source}
// Pose: the camera (x right, y down, z front) in the body frame B (x front, y left, z up),
//       Rotation = Rz(z) Ry(y) Rx(x) [deg]
// baseline: stereo baseline of the depth sensor [m] (sign as in etc/calibration); range: valid depth [m]

image_width     = {c.width};
image_height    = {c.height};
baseline        = {cfg(-abs(c.baseline))};
range           = [{cfg(c.depth_range[0])}, {cfg(c.depth_range[1])}];

Pose =
{{
    Rotation =
    {{
        x = {cfg(x)};
        y = {cfg(y)};
        z = {cfg(z)};
    }};
    Translation =
    {{
        x = 0.0;
        y = 0.0;
        z = 0.0;
    }};
}};

// Colour camera
LeftSensor =
{{
    channels            = 3;
{left}
}};

// Depth, registered to the colour camera
RightSensor =
{{
    channels            = 1;
{left}
}};
"""


def imu_cal_text(c):
    x, y, z = (math.degrees(a) for a in euler_zyx(c.T_B_I[:3, :3]))
    t = c.T_B_I[:3, 3]
    matrix = "\n".join("//   [" + ", ".join(f"{v: .9f}" for v in row) + "]" for row in c.T_B_I)
    n = c.noise
    kind = ("per-sample standard deviations, as ThreadSLAM uses them (VINS-style)" if c.noise_kind == "vins"
            else "the dataset's own values")
    return f"""// {c.sensor}: IMU
// Written by tools/dataset2cybercortex.py from {c.source}
// Pose: the IMU frame I in the body frame B (x front, y left, z up), Rotation = Rz(z) Ry(y) Rx(x) [deg], i.e. T_B_I =
{matrix}

Pose =
{{
    Rotation =
    {{
        x = {cfg(x)};
        y = {cfg(y)};
        z = {cfg(z)};
    }};
    Translation =
    {{
        x = {cfg(t[0])};
        y = {cfg(t[1])};
        z = {cfg(t[2])};
    }};
}};

BiasAccel =
{{
    x = 0.0;
    y = 0.0;
    z = 0.0;
}};

BiasGyro =
{{
    x = 0.0;
    y = 0.0;
    z = 0.0;
}};

// Noise: {kind}
Noise =
{{
    acc_noise_stddev    = {cfg(n["acc_noise_stddev"])};
    gyro_noise_stddev   = {cfg(n["gyro_noise_stddev"])};
    acc_noise_randwalk  = {cfg(n["acc_noise_randwalk"])};
    gyro_noise_randwalk = {cfg(n["gyro_noise_randwalk"])};
}};
"""


# ------------------------------------------------------------------------------------------------ output
def is_converted(d):
    """A folder written by this script (only those are replaced with --force)."""
    if d.name.endswith(".partial"):
        return True
    try:
        return json.loads((d / "sequence.json").read_text())["converter"]["script"].endswith("dataset2cybercortex.py")
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save_image(src, dst, link):
    """Writes an image (array) as PNG, or copies / links an image file."""
    if isinstance(src, np.ndarray):
        ok, buf = cv2.imencode(".png", src)
        if not ok:
            raise IOError(f"cannot encode {dst}")
        dst.write_bytes(buf.tobytes())
    elif link == "hardlink":
        os.link(src, dst)
    elif link == "symlink":
        os.symlink(Path(src).resolve(), dst)
    else:
        shutil.copyfile(src, dst)


class SequenceWriter:
    """Collects the frames and IMU samples of one sequence and writes it in the CyberCortex.AI format."""

    def __init__(self, final_dir, args):
        self.final = final_dir
        self.dir = final_dir.with_name(final_dir.name + ".partial")
        self.delay = int(args.camera_delay_ms)
        self.packet = int(args.imu_packet_ms)
        self.link = getattr(args, "link", "copy")
        self.frames = {}                    # timestamp_stop -> timestamp_image
        self.duplicates = 0
        self.imu = None
        self.notes = []
        if self.dir.exists():
            shutil.rmtree(self.dir)         # left by an interrupted conversion
        self.left = self.dir / f"datastream_{CAM_ID}" / "samples" / "0" / "left"
        self.right = self.dir / f"datastream_{CAM_ID}" / "samples" / "0" / "right"
        self.imu_dir = self.dir / f"datastream_{IMU_ID}" / "samples"
        for d in (self.left, self.right, self.imu_dir):
            d.mkdir(parents=True)
        self.pool = ThreadPoolExecutor(max_workers=max(1, args.jobs))
        self.pending = deque()
        self.max_pending = 4 * max(1, args.jobs)

    def add_frame(self, t_image_ms, color, depth):
        """color, depth: image arrays (written as PNG) or image files (copied / linked)."""
        stop = int(t_image_ms) + self.delay
        if stop in self.frames:
            self.duplicates += 1
            return
        self.frames[stop] = int(t_image_ms)
        for src, d in ((color, self.left), (depth, self.right)):
            self.pending.append(self.pool.submit(save_image, src, d / f"{stop}.png", self.link))
        while len(self.pending) > self.max_pending:
            self.pending.popleft().result()

    def set_imu(self, t_ns, acc, gyro):
        """IMU samples: time [ns], specific force [m/s^2], angular rate [rad/s], in the IMU frame."""
        t_ns, acc, gyro = np.asarray(t_ns, np.int64), np.asarray(acc, float), np.asarray(gyro, float)
        ok = np.isfinite(acc).all(1) & np.isfinite(gyro).all(1)
        if (~ok).sum():
            self.notes.append(f"{int((~ok).sum())} IMU samples with missing values dropped")
        t_ns, acc, gyro = t_ns[ok], acc[ok], gyro[ok]
        t_ms = (t_ns + 500_000) // 1_000_000
        ms, idx, counts = np.unique(t_ms, return_inverse=True, return_counts=True)
        if len(ms) < len(t_ms):             # several samples on one millisecond: their mean
            a, g = np.zeros((len(ms), 3)), np.zeros((len(ms), 3))
            np.add.at(a, idx, acc)
            np.add.at(g, idx, gyro)
            acc, gyro = a / counts[:, None], g / counts[:, None]
            self.notes.append(f"{len(t_ms) - len(ms)} IMU samples on the same millisecond as another averaged with it")
        if len(ms) < 2:
            raise ValueError("no IMU data")
        med = float(np.median(np.linalg.norm(acc, axis=1)))
        if not ACC_RANGE[0] <= med <= ACC_RANGE[1]:
            raise ValueError(f"median |acc| is {med:.3f} m/s^2: the accelerometer units are not m/s^2")
        self.imu = (ms, acc, gyro, len(t_ns))

    def finish(self, calib, dataset, name, source, write_gt, ground_truth_meta):
        while self.pending:
            self.pending.popleft().result()
        self.pool.shutdown()
        if len(self.frames) < 2:
            raise ValueError("fewer than 2 RGB-D frames")
        if self.imu is None:
            raise ValueError("no IMU data")
        if self.duplicates:
            self.notes.append(f"{self.duplicates} frames on the millisecond of an earlier frame dropped")

        # Camera
        stops = sorted(self.frames)
        images = np.array([self.frames[s] for s in stops])
        period = int(round(float(np.median(np.diff(images)))))
        lines = ["timestamp_stop,sampling_time,timestamp_image_0,left_file_path_0,right_file_path_0"]
        prev = stops[0] - period
        for s in stops:
            lines.append(f"{s},{s - prev},{self.frames[s]},samples/0/left/{s}.png,samples/0/right/{s}.png")
            prev = s
        cam_ds = self.dir / f"datastream_{CAM_ID}"
        (cam_ds / "data_descriptor.csv").write_text("\n".join(lines) + "\n")
        (cam_ds / "calibration.cal").write_text(camera_cal_text(calib))

        # IMU, in packets of self.packet ms delivered at their last sample
        ms, acc, gyro, n_raw = self.imu
        bins = (ms - ms[0]) // self.packet
        starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
        ends = np.r_[starts[1:], len(ms)]
        imu_stops = []
        lines = ["timestamp_stop,sampling_time,imu_file_path"]
        prev = int(ms[0]) - self.packet
        for a, b in zip(starts, ends):
            s = int(ms[b - 1])
            rows = ["timestamp,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z"]
            rows += [f"{int(ms[k])},{acc[k, 0]:.9g},{acc[k, 1]:.9g},{acc[k, 2]:.9g},"
                     f"{gyro[k, 0]:.9g},{gyro[k, 1]:.9g},{gyro[k, 2]:.9g}" for k in range(a, b)]
            (self.imu_dir / f"{s}.csv").write_text("\n".join(rows) + "\n")
            lines.append(f"{s},{max(1, s - prev)},samples/{s}.csv")
            imu_stops.append(s)
            prev = s
        imu_ds = self.dir / f"datastream_{IMU_ID}"
        (imu_ds / "data_descriptor.csv").write_text("\n".join(lines) + "\n")
        (imu_ds / "calibration.cal").write_text(imu_cal_text(calib))

        # Replay order. The core takes the first row as its time origin without loading its samples: an empty row
        rows = {}
        for s in stops:
            rows.setdefault(s, [-1, -1])[0] = s
        for s in imu_stops:
            rows.setdefault(s, [-1, -1])[1] = s
        keys = sorted(rows)
        lines = [f"timestamp_stop,datastream_{CAM_ID},datastream_{IMU_ID}", f"{keys[0] - 1},-1,-1"]
        lines += [f"{k},{rows[k][0]},{rows[k][1]}" for k in keys]
        (self.dir / "sampling_timestamps_sync.csv").write_text("\n".join(lines) + "\n")
        (self.dir / "datablock_descriptor.csv").write_text(
            "core_id,filter_id,name,type,output_data_type,input_sources\n"
            f"1,{CAM_ID},{CAM_NAME},{CAM_TYPE},{CAM_OUTPUT},\n"
            f"1,{IMU_ID},{IMU_NAME},{IMU_TYPE},{IMU_OUTPUT},\n")

        write_gt(self.dir)

        imu_rate = (len(ms) - 1) / ((ms[-1] - ms[0]) / 1000.0)
        t_first, t_last = images[0] / 1000.0, images[-1] / 1000.0
        meta = {
            "dataset": dataset,
            "sequence": name,
            "sensor": calib.sensor,
            "source": source,
            "frames": len(stops),
            "camera_rate_hz": round(1000.0 / period, 2),
            "imu_samples": int(len(ms)),
            "imu_samples_published": int(n_raw),
            "imu_rate_hz": round(float(imu_rate), 1),
            "t_first_s": t_first,
            "t_last_s": t_last,
            "duration_s": round(t_last - t_first, 3),
            "ground_truth": ground_truth_meta,
            "calibration": {
                "source": calib.source,
                "imu_noise": calib.noise_kind,
                "imu_noise_written": calib.noise,
                "imu_noise_dataset": calib.dataset_noise,
                "T_B_I": [[round(float(v), 12) for v in row] for row in calib.T_B_I],
                "depth_range_m": list(calib.depth_range),
            },
            "replay": {"camera_delay_ms": self.delay, "imu_packet_ms": self.packet},
            "cyc_conf": {"baselines.imu_rate": int(round(imu_rate))},
            "notes": self.notes,
            "converter": {"script": "tools/dataset2cybercortex.py", "format": FORMAT_VERSION,
                          "created": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        }
        (self.dir / "sequence.json").write_text(json.dumps(meta, indent=2) + "\n")

        if self.final.exists():             # --force: replace the earlier conversion
            shutil.rmtree(self.final)
        os.replace(self.dir, self.final)
        return meta

    def abort(self):
        for f in self.pending:
            f.cancel()
        self.pool.shutdown(wait=True)


def progress(label, n, last=[0.0]):
    if sys.stdout.isatty() and time.time() - last[0] > 0.5:
        last[0] = time.time()
        print(f"\r  {label}: {n} frames", end="", flush=True)


# ------------------------------------------------------------------------------------------------ ground truth
def read_numeric_rows(path):
    """Rows of numbers of a text file (comma or white space separated), without comment and header lines."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append([float(v) for v in line.replace(",", " ").split()])
            except ValueError:
                continue
    if not rows or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(f"{path}: no rows, or rows of different lengths")
    return np.array(rows)


def vcu_ground_truth(gt_path, calib):
    """Writes the published ground truth (pose of the IMU) and the pose of the body frame B derived from it."""
    gt = read_numeric_rows(gt_path)
    if gt.shape[1] != 8:
        raise ValueError(f"{gt_path}: expected 8 columns (t x y z qx qy qz qw), found {gt.shape[1]}")
    R_WI = quat_to_rot(gt[:, 4:8])
    R_WB = R_WI @ calib.T_I_B[:3, :3]
    p_WB = gt[:, 1:4] + R_WI @ calib.T_I_B[:3, 3]
    q_WB = rot_to_quat(R_WB)

    def write(d):
        shutil.copyfile(gt_path, d / "groundtruth.txt")
        lines = ["# ground-truth pose of the CyberCortex.AI body frame B, from the VCU-RVI ground truth of the IMU"
                 " (groundtruth.txt): T_W_B = T_W_I * T_I_B",
                 "# timestamp[s] tx ty tz qx qy qz qw"]
        lines += [f"{t:.9f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}"
                  for t, p, q in zip(gt[:, 0], p_WB, q_WB)]
        (d / "groundtruth_body.txt").write_text("\n".join(lines) + "\n")

    meta = {"file": "groundtruth.txt", "body_file": "groundtruth_body.txt", "orientation": True,
            "frame": "body frame B (published: IMU, motion capture at 120 Hz)", "published_file": gt_path.name}
    return write, meta, gt[:, 0]


def rover_ground_truth(gt_path, calib):
    """Writes the published ground truth (prism positions, no orientation)."""
    gt = read_numeric_rows(gt_path)
    if gt.shape[1] not in (4, 8):
        raise ValueError(f"{gt_path}: expected 4 or 8 columns (t x y z [qx qy qz qw]), found {gt.shape[1]}")

    def write(d):
        shutil.copyfile(gt_path, d / "groundtruth.txt")

    meta = {"file": "groundtruth.txt", "orientation": False,
            "frame": "position of the total-station prism (no orientation)",
            "gt_point_in_body_m": [round(float(v), 6) for v in calib.prism_B], "published_file": gt_path.name}
    return write, meta, gt[:, 0]


# ------------------------------------------------------------------------------------------------ VCU-RVI
def image_array(msg, kind):
    """sensor_msgs/Image -> BGR colour (uint8) or depth in millimetres (uint16)."""
    enc = msg.encoding.lower()
    channels, dtype = {"8uc3": (3, "u1"), "rgb8": (3, "u1"), "bgr8": (3, "u1"), "8uc1": (1, "u1"), "mono8": (1, "u1"),
                       "16uc1": (1, "u2"), "mono16": (1, "u2"), "32fc1": (1, "f4")}.get(enc, (None, None))
    if channels is None:
        raise ValueError(f"unsupported image encoding '{msg.encoding}'")
    dt = np.dtype(dtype).newbyteorder(">" if msg.is_bigendian else "<")
    row = np.frombuffer(np.asarray(msg.data, np.uint8).tobytes(), np.uint8).reshape(msg.height, msg.step)
    img = row[:, :msg.width * channels * dt.itemsize].copy().view(dt).reshape(msg.height, msg.width, channels)
    img = img[:, :, 0] if channels == 1 else img
    if kind == "color":
        if channels != 3:
            raise ValueError(f"colour image with encoding '{msg.encoding}'")
        rgb = enc == "rgb8" or (enc == "8uc3" and VCU_8UC3_ORDER == "rgb")
        return np.ascontiguousarray(img[:, :, ::-1] if rgb else img)
    if enc == "32fc1":                      # metres
        m = np.nan_to_num(img.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) * 1000.0
        return np.clip(np.rint(m), 0, 65535).astype(np.uint16)
    if channels != 1 or dt.itemsize != 2:
        raise ValueError(f"depth image with encoding '{msg.encoding}'")
    return img.astype(np.uint16)


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def convert_vcu_bag(bag, writer, calib, match_ns):
    try:
        from rosbags.highlevel import AnyReader
    except ImportError:
        sys.exit("reading the VCU-RVI bags needs rosbags: pip install rosbags")
    kw = {}
    try:
        from rosbags.typesys import Stores, get_typestore
        kw["default_typestore"] = get_typestore(Stores.ROS1_NOETIC)
    except ImportError:
        pass
    imu_t, imu_a, imu_g = [], [], []
    pending = {"color": {}, "depth": {}}
    unmatched = {"color": 0, "depth": 0}
    with AnyReader([Path(bag)], **kw) as reader:
        conns = {c.topic: c for c in reader.connections}
        missing = [t for t in VCU_TOPICS.values() if t not in conns]
        if missing:
            raise ValueError(f"topics {missing} not in the bag (it has {sorted(conns)})")
        kinds = {VCU_TOPICS[k]: k for k in VCU_TOPICS}
        for conn, _, raw in reader.messages(connections=[conns[t] for t in VCU_TOPICS.values()]):
            kind = kinds[conn.topic]
            msg = reader.deserialize(raw, conn.msgtype)
            t = stamp_ns(msg.header.stamp)
            if kind == "imu":
                imu_t.append(t)
                imu_a.append((msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z))
                imu_g.append((msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z))
                continue
            img = image_array(msg, kind)
            if img.shape[:2] != (calib.height, calib.width):
                raise ValueError(f"{conn.topic}: {img.shape[1]} x {img.shape[0]} images, the calibration is for "
                                 f"{calib.width} x {calib.height}")
            other = "depth" if kind == "color" else "color"
            near = min(pending[other], key=lambda s: abs(s - t), default=None)
            if near is not None and abs(near - t) <= match_ns:
                o = pending[other].pop(near)
                color, depth, t_img = (img, o, t) if kind == "color" else (o, img, near)
                writer.add_frame((t_img + 500_000) // 1_000_000, color, depth)
                progress(writer.final.name, len(writer.frames))
            else:
                pending[kind][t] = img
            for k in pending:               # the other stream has gone past these
                for s in [s for s in pending[k] if s < t - 1_000_000_000]:
                    del pending[k][s]
                    unmatched[k] += 1
    for k in pending:
        unmatched[k] += len(pending[k])
    raw_acc = np.array(imu_a)
    med = float(np.median(np.linalg.norm(raw_acc, axis=1))) if len(raw_acc) else 0.0
    if not 0.7 <= med <= 1.3:
        raise ValueError(f"median |acc| in the bag is {med:.3f}: expected about 1 (g), as in the published VCU-RVI bags")
    writer.set_imu(imu_t, VCU_ACC_TO_SI * raw_acc, imu_g)
    if unmatched["color"]:
        writer.notes.append(f"{unmatched['color']} colour images without a depth image dropped")
    if unmatched["depth"]:
        writer.notes.append(f"{unmatched['depth']} depth images without a colour image left out")
    writer.notes.append("accelerometer converted from g (gravity-vector sign) to specific force in m/s^2")


def vcu_ground_truth_path(bag):
    names = {bag.stem.replace("-", "_") + "_gt.csv", bag.stem + "_gt.csv"}
    for d in (bag.parent, bag.parent / "groundtruth", bag.parent.parent / "groundtruth", bag.parent.parent):
        for n in names:
            if (d / n).is_file():
                return d / n
    return None


# ------------------------------------------------------------------------------------------------ ROVER
def rover_image_list(cam_dir, kind):
    """[(t [s], file)] of the colour or depth images: from rgb.txt / depth.txt, else from the file names."""
    listing = cam_dir / f"{kind}.txt"
    out = []
    if listing.is_file():
        with open(listing, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and not parts[0].startswith("#"):
                    out.append((float(parts[0]), cam_dir / parts[1]))
    else:
        for p in (cam_dir / kind).glob("*.png"):
            m = re.match(r"(\d+\.\d+)", p.name)
            if m:
                out.append((float(m.group(1)), p))
    out.sort(key=lambda e: e[0])
    if not out:
        raise ValueError(f"no {kind} images in {cam_dir}")
    missing = [str(p) for _, p in out if not p.is_file()]
    if missing:
        raise ValueError(f"{len(missing)} {kind} images listed but missing, e.g. {missing[0]}")
    return out


def associate(t_a, t_b, max_dt):
    """Index pairs (i, j) of the closest stamps, each used once, at most max_dt apart."""
    t_a, t_b = np.asarray(t_a), np.asarray(t_b)
    j = np.clip(np.searchsorted(t_b, t_a), 1, len(t_b) - 1)
    j = np.where(np.abs(t_b[j - 1] - t_a) <= np.abs(t_b[j] - t_a), j - 1, j)
    cand = sorted((abs(t_b[jj] - t_a[i]), i, jj) for i, jj in enumerate(j) if abs(t_b[jj] - t_a[i]) <= max_dt)
    used_a, used_b, pairs = set(), set(), []
    for _, i, jj in cand:
        if i not in used_a and jj not in used_b:
            used_a.add(i)
            used_b.add(jj)
            pairs.append((i, jj))
    return sorted(pairs)


def convert_rover(rec, writer, calib, match_s):
    cam = find_dir(rec, ROVER_CAMERA_DIR)
    rgb, depth = rover_image_list(cam, "rgb"), rover_image_list(cam, "depth")
    c0 = cv2.imread(str(rgb[0][1]), cv2.IMREAD_UNCHANGED)
    d0 = cv2.imread(str(depth[0][1]), cv2.IMREAD_UNCHANGED)
    if c0 is None or d0 is None or c0.ndim != 3 or d0.dtype != np.uint16:
        raise ValueError(f"unexpected images: {rgb[0][1]} {None if c0 is None else c0.shape}, "
                         f"{depth[0][1]} {None if d0 is None else (d0.shape, d0.dtype)}")
    if c0.shape[:2] != (calib.height, calib.width) or d0.shape != (calib.height, calib.width):
        raise ValueError(f"images of {c0.shape[1]} x {c0.shape[0]}, the calibration is for {calib.width} x {calib.height}")
    pairs = associate([t for t, _ in rgb], [t for t, _ in depth], match_s)
    for i, j in pairs:
        writer.add_frame(int(round(rgb[i][0] * 1000.0)), rgb[i][1], depth[j][1])
        progress(writer.final.name, len(writer.frames))
    if len(rgb) - len(pairs):
        writer.notes.append(f"{len(rgb) - len(pairs)} colour images without a depth image dropped")
    if len(depth) - len(pairs):
        writer.notes.append(f"{len(depth) - len(pairs)} depth images without a colour image left out")
    imu_file = cam / "imu" / "imu.txt"
    if not imu_file.is_file():
        raise ValueError(f"no {imu_file}")
    imu = np.loadtxt(imu_file, delimiter=",", ndmin=2)
    if imu.shape[1] != 7:
        raise ValueError(f"{imu_file}: expected 7 columns (t acc_xyz gyro_xyz), found {imu.shape[1]}")
    imu = imu[np.argsort(imu[:, 0], kind="stable")]
    writer.set_imu(np.rint(imu[:, 0] * 1e9).astype(np.int64), imu[:, 1:4], imu[:, 4:7])


def find_dir(parent, name):
    """parent/name, the name compared without case."""
    for p in parent.iterdir():
        if p.is_dir() and p.name.lower() == name.lower():
            return p
    raise ValueError(f"no {name}/ in {parent}")


def rover_name(rec):
    """Name of a ROVER recording from its folder or the folders above it, None if it cannot be told."""
    known = {n: n for n in ROVER_RECORDINGS}
    known.update({ROVER_CONDITION_RE.sub("_", n): n for n in ROVER_RECORDINGS})   # download server's zip names
    parts = [rec.name] + [p.name for p in rec.parents][:3]
    for k, p in enumerate(parts):
        stem = re.sub(r"\.zip$", "", p)
        if stem in known:
            return known[stem]
        if k + 1 < len(parts):              # <location>/<date>, e.g. garden_small/2023-08-18
            joined = f"{parts[k + 1]}_{stem}"
            if joined in known:
                return known[joined]
    return None


# ------------------------------------------------------------------------------------------------ main
@dataclass
class Job:
    name: str
    input: Path
    gt: Path
    calib_file: Path


def find_vcu_jobs(inputs, args):
    bags = []
    for p in inputs:
        if p.is_file() and p.suffix == ".bag":
            bags.append(p)
        elif p.is_dir():
            bags += sorted(q for q in p.rglob("*.bag") if not q.name.startswith("."))
        else:
            sys.exit(f"not a bag or a folder: {p}")
    jobs = []
    for b in bags:
        name = args.name or b.stem
        gt = args.gt or vcu_ground_truth_path(b)
        calib = args.calib or find_upwards(b.parent, (VCU_CALIB["file"],))
        if name not in VCU_SEQUENCES:
            print(f"note: {b.name} is not one of the 39 VCU-RVI sequences")
        jobs.append(Job(name, b, gt, calib))
    return jobs


def find_rover_recordings(folder, depth=4):
    """Folders holding a realsense_D435i/ folder, from folder down (not into the recordings)."""
    out = []

    def walk(d, k):
        try:
            children = sorted(c for c in d.iterdir() if c.is_dir())
        except OSError:
            return
        if any(c.name.lower() == ROVER_CAMERA_DIR.lower() for c in children):
            out.append(d)
        elif k < depth:
            for c in children:
                walk(c, k + 1)

    walk(folder, 0)
    return out


def find_rover_jobs(inputs, args):
    recs = []
    for p in inputs:
        if not p.is_dir():
            sys.exit(f"not a folder: {p}")
        recs += find_rover_recordings(p)
    jobs = []
    for r in recs:
        name = args.name or rover_name(r)
        if name is None:
            sys.exit(f"cannot tell which ROVER recording {r} is (its archive unpacks into a folder named after the "
                     f"date only): unpack each archive into a folder named after it, e.g. "
                     f"garden_small_summer_2023-08-18/{r.name}/, or give the name with --name")
        gt = args.gt or next((r / n for n in ROVER_GT_FILES if (r / n).is_file()), None)
        calib = args.calib or find_upwards(r, (ROVER_CALIB["file"],))
        jobs.append(Job(name, r, gt, calib))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                 epilog="See the top of this file for the output format and the conventions.")
    ap.add_argument("dataset", choices=("vcu_rvi", "rover"))
    ap.add_argument("inputs", nargs="+", type=Path,
                    help="vcu_rvi: bags or folders with bags; rover: recordings or folders with recordings")
    ap.add_argument("-o", "--out", type=Path, required=True,
                    help="root of the converted datasets: writes <out>/<dataset>/<sequence>/ (run_eval.py --data)")
    ap.add_argument("--seqs", help="comma list of sequence names or patterns to convert, e.g. 'lab-simple*,hall1'")
    ap.add_argument("--name", help="sequence name (one input only; default: the bag's name, the ROVER recording's name)")
    ap.add_argument("--gt", type=Path, help="ground-truth file (one input only; default: found next to the input)")
    ap.add_argument("--calib", type=Path, help="calibration file: VCU-RVI struct_core_v2.yaml, ROVER calib_d435i.yaml "
                    "(default: found next to the input, else the published values built in)")
    ap.add_argument("--imu-noise", choices=("vins", "dataset"), default="vins",
                    help="IMU noise written to the calibration (default vins: as ThreadSLAM runs)")
    ap.add_argument("--depth-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                    help="valid depth [m] (default: VCU-RVI 0.3 10, ROVER 0.2 10)")
    ap.add_argument("--camera-delay-ms", type=int, default=50,
                    help="delivery of a camera frame after its capture (default 50)")
    ap.add_argument("--imu-packet-ms", type=int, default=20, help="IMU packet length (default 20)")
    ap.add_argument("--match-ms", type=float, default=5.0, help="max. colour-depth time difference (default 5)")
    ap.add_argument("--link", choices=("copy", "hardlink", "symlink"), default="copy",
                    help="ROVER: copy the images (default) or link them (hardlink: same file system)")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="image writers (default %(default)s)")
    ap.add_argument("--force", action="store_true", help="convert again a sequence converted before")
    ap.add_argument("--dry-run", action="store_true", help="list what would be converted, write nothing")
    args = ap.parse_args()
    args.inputs = [Path(os.path.abspath(p)) for p in args.inputs]

    jobs = find_vcu_jobs(args.inputs, args) if args.dataset == "vcu_rvi" else find_rover_jobs(args.inputs, args)
    if args.seqs:
        pats = [s.strip() for s in args.seqs.split(",") if s.strip()]
        jobs = [j for j in jobs if any(fnmatch.fnmatchcase(j.name, p) for p in pats)]
    if not jobs:
        sys.exit("nothing to convert")
    if (args.name or args.gt) and len(jobs) > 1:
        sys.exit("--name and --gt need a single input sequence")
    if len({j.name for j in jobs}) < len(jobs):
        sys.exit("several inputs have the same sequence name: " + ", ".join(sorted(j.name for j in jobs)))

    out_root = args.out / args.dataset
    make_calib = vcu_calibration if args.dataset == "vcu_rvi" else rover_calibration
    print(f"{len(jobs)} sequence(s) -> {out_root}")
    failed, done, skipped = [], [], []
    for j in jobs:
        final = out_root / j.name
        state = "exists" if final.exists() else "new"
        print(f"{j.name}: {j.input}\n  ground truth: {j.gt or 'NOT FOUND'}\n  calibration: {j.calib_file or 'built-in'}"
              f"\n  output: {final} ({state})")
        if args.dry_run:
            continue
        if j.gt is None:
            failed.append((j.name, "no ground truth (give it with --gt)"))
            continue
        if final.exists() and not args.force:
            print("  skipped: converted before (--force converts it again)")
            skipped.append(j.name)
            continue
        if final.exists() and not is_converted(final):
            failed.append((j.name, f"{final} exists and was not written by this script: not replaced"))
            continue
        t0 = time.time()
        writer = None
        try:
            calib = make_calib(j.calib_file, args.imu_noise, tuple(args.depth_range) if args.depth_range else None)
            if args.dataset == "vcu_rvi":
                write_gt, gt_meta, gt_t = vcu_ground_truth(j.gt, calib)
            else:
                write_gt, gt_meta, gt_t = rover_ground_truth(j.gt, calib)
            out_root.mkdir(parents=True, exist_ok=True)
            writer = SequenceWriter(final, args)
            if args.dataset == "vcu_rvi":
                convert_vcu_bag(j.input, writer, calib, int(args.match_ms * 1e6))
            else:
                convert_rover(j.input, writer, calib, args.match_ms / 1000.0)
            source = {"input": str(j.input), "ground_truth": str(j.gt)}
            meta = writer.finish(calib, args.dataset, j.name, source, write_gt, gt_meta)
        except (ValueError, OSError) as e:
            if writer is not None:
                writer.abort()
            print(f"\n  FAILED: {e}")
            failed.append((j.name, str(e)))
            continue
        except KeyboardInterrupt:
            if writer is not None:
                writer.abort()
            sys.exit(f"\ninterrupted: {final.name}.partial is incomplete (removed at the next conversion)")
        inside = ((gt_t >= meta["t_first_s"]) & (gt_t <= meta["t_last_s"])).mean()
        print(f"\r  {meta['frames']} frames ({meta['camera_rate_hz']} Hz), {meta['imu_samples']} IMU samples "
              f"({meta['imu_rate_hz']} Hz), {meta['duration_s']:.1f} s; {100 * inside:.0f}% of the ground-truth "
              f"samples within the images; {time.time() - t0:.0f} s")
        for n in meta["notes"]:
            print(f"  note: {n}")
        done.append(j.name)

    if args.dry_run:
        return
    print(f"\n{len(done)} converted, {len(skipped)} skipped, {len(failed)} failed")
    for name, why in failed:
        print(f"  {name}: {why}")
    if done or skipped:
        print(f"\nNext:\n  python tools/run_eval.py {args.dataset} --data {args.out}"
              f"\n  python tools/check_eval.py {args.dataset} --data {args.out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
