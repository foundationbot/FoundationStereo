"""Stereo calibration and rectification from an OKVIS rig yaml.

The rig yaml (e.g. /etc/okvis/mk13_stereo.yaml, staged per-robot on the
node at /etc/phantomos/okvis) is the single source of calibration truth on
the robots — the same file OKVIS itself loads. Parsing it here means this
node can never drift from what the VIO uses.

FoundationStereo requires rectified, undistorted stereo with horizontal
epipolar lines. The rig cameras are pinhole-equidistant (fisheye), so the
rectification goes through cv2.fisheye. The output size defaults to the
rig's stereo_network_width/height (512x320 on mk13), which is also the
/depth_image wire ceiling (DEPTH_IMAGE_MAX_WIDTH x MAX_HEIGHT) and happens
to be 32-divisible, so no InputPadder is needed downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml


@dataclass
class CameraCalib:
    K: np.ndarray  # 3x3
    dist: np.ndarray  # (4,) or (4+,) distortion coefficients
    distortion_type: str  # "equidistant" | "radialtangential"
    T_SC: np.ndarray  # 4x4, camera-to-sensor(body)
    width: int
    height: int
    dma_queue: int  # which /video_*_camN pair this eye is served by


@dataclass
class RigCalib:
    left: CameraCalib
    right: CameraCalib
    net_width: int | None = None  # rig's stereo_network_width, if declared
    net_height: int | None = None
    fov_scale: float = 1.0
    extra: dict = field(default_factory=dict)


def _load_opencv_yaml(path: str) -> dict:
    # OKVIS configs start with "%YAML:1.0", which PyYAML rejects as an
    # unsupported version directive. The rest of the document is plain YAML.
    with open(path, "r") as fh:
        text = "\n".join(
            line for line in fh.read().splitlines() if not line.startswith("%YAML")
        )
    return yaml.safe_load(text)


def load_rig(path: str) -> RigCalib:
    """Parse an OKVIS rig yaml into the two stereo eyes.

    Eye order comes from camera_parameters.deep_stereo_indices ([left, right],
    same convention OKVIS's own dense-stereo path uses), falling back to file
    order which the rig yamls document as cam0=LEFT.
    """
    doc = _load_opencv_yaml(path)
    cams = doc["cameras"]
    params = doc.get("camera_parameters", {}) or {}
    idx = params.get("deep_stereo_indices", [0, 1])
    if len(idx) != 2:
        raise ValueError(f"deep_stereo_indices must name [left, right], got {idx}")

    def parse(entry: dict) -> CameraCalib:
        fx, fy = entry["focal_length"]
        cx, cy = entry["principal_point"]
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        w, h = entry["image_dimension"]
        if "dma_queue" not in entry:
            raise ValueError(
                "camera entry has no dma_queue — cannot tell which /video_*_camN "
                "queue serves this eye; pass --left-cam/--right-cam explicitly"
            )
        return CameraCalib(
            K=K,
            dist=np.asarray(entry["distortion_coefficients"], dtype=np.float64),
            distortion_type=entry.get("distortion_type", "equidistant"),
            T_SC=np.asarray(entry["T_SC"], dtype=np.float64).reshape(4, 4),
            width=int(w),
            height=int(h),
            dma_queue=int(entry["dma_queue"]),
        )

    rig = RigCalib(left=parse(cams[idx[0]]), right=parse(cams[idx[1]]))
    rig.net_width = params.get("stereo_network_width")
    rig.net_height = params.get("stereo_network_height")
    rig.fov_scale = float(params.get("fov_scale", 1.0))
    return rig


class StereoRectifier:
    """Precomputed rectification maps for one stereo pair at a fixed output size.

    After construction, `fx/fy/cx/cy` are the intrinsics OF THE RECTIFIED
    OUTPUT (what must go on the /depth_image wire — never the raw rig values),
    and `baseline_m` is the rectified baseline for disparity->depth.
    """

    def __init__(self, rig: RigCalib, out_width: int, out_height: int):
        L, R = rig.left, rig.right
        if (L.width, L.height) != (R.width, R.height):
            raise ValueError("stereo eyes have different native resolutions")
        size_in = (L.width, L.height)
        size_out = (out_width, out_height)

        # Relative extrinsics: x_R = R_rel x_L + t_rel. T_SC is camera->body,
        # so T_RL = inv(T_SC_right) @ T_SC_left.
        T_RL = np.linalg.inv(R.T_SC) @ L.T_SC
        # ascontiguousarray: cv2 rejects the non-contiguous views slicing makes.
        R_rel = np.ascontiguousarray(T_RL[:3, :3])
        t_rel = np.ascontiguousarray(T_RL[:3, 3].reshape(3, 1))

        if L.distortion_type == "equidistant":
            D_l = L.dist[:4].reshape(4, 1)
            D_r = R.dist[:4].reshape(4, 1)
            R1, R2, P1, P2, self.Q = cv2.fisheye.stereoRectify(
                L.K, D_l, R.K, D_r, size_in, R_rel, t_rel,
                flags=cv2.CALIB_ZERO_DISPARITY,
                newImageSize=size_out,
                balance=0.0,
                fov_scale=rig.fov_scale,
            )
            self._map_l = cv2.fisheye.initUndistortRectifyMap(
                L.K, D_l, R1, P1, size_out, cv2.CV_16SC2)
            self._map_r = cv2.fisheye.initUndistortRectifyMap(
                R.K, D_r, R2, P2, size_out, cv2.CV_16SC2)
        elif L.distortion_type == "radialtangential":
            R1, R2, P1, P2, self.Q = cv2.stereoRectify(
                L.K, L.dist, R.K, R.dist, size_in, R_rel, t_rel,
                flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)[:5]
            self._map_l = cv2.initUndistortRectifyMap(
                L.K, L.dist, R1, P1[:3, :3], size_out, cv2.CV_16SC2)
            self._map_r = cv2.initUndistortRectifyMap(
                R.K, R.dist, R2, P2[:3, :3], size_out, cv2.CV_16SC2)
        else:
            raise ValueError(f"unsupported distortion_type {L.distortion_type!r}")

        self.width, self.height = out_width, out_height
        self.fx = float(P1[0, 0])
        self.fy = float(P1[1, 1])
        self.cx = float(P1[0, 2])
        self.cy = float(P1[1, 2])
        # P2[0,3] = -fx * baseline for a rectified horizontal pair.
        self.baseline_m = float(abs(P2[0, 3]) / P2[0, 0])
        if not (0.005 < self.baseline_m < 1.0):
            raise ValueError(
                f"rectified baseline {self.baseline_m:.4f} m is implausible — "
                "T_SC blocks are inconsistent or the eyes are swapped"
            )

    def rectify(self, left_img: np.ndarray, right_img: np.ndarray):
        lr = cv2.remap(left_img, *self._map_l, interpolation=cv2.INTER_LINEAR)
        rr = cv2.remap(right_img, *self._map_r, interpolation=cv2.INTER_LINEAR)
        return lr, rr
