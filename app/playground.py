"""Measure from any rectified stereo pair: depth, floor, point heights and point-to-point widths.

No Streamlit in here, so it can be tested on its own. It reuses the project's matcher, floor fit and patch-reliability gate.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from slam_for_ada.calib.undistort import RefUndistorter
from slam_for_ada.config import load_config
from slam_for_ada.dataio.frame_cache import load_camera_set
from slam_for_ada.datatypes import CameraPair, DepthMap, FrameRef, Plane3D, RectifiedPair
from slam_for_ada.pipeline import VisionPipeline
from slam_for_ada.vision.depth_stack import DepthStack
from slam_for_ada.vision.floor_plane import fit_floor
from slam_for_ada.vision.geometry import backproject_points
from slam_for_ada.vision.measure import roi_depth
from slam_for_ada.vision.stereo_depth import SgbmDepth

IN_PER_M = 39.3701
FLOOR_SIGMA_M = 0.015  # frame-to-frame floor spread measured on the ISEC rig
CLICK_SIGMA_PX = 2.0  # how precisely a person can click a point
# Smallest uncertainty a clicked value may claim: clicks on 15 tape-measured ISEC spots erred by about 1.5 in RMS (worst 3.1 in).
MIN_CLICK_SIGMA_IN = 1.5

SAMPLES = {
    "Wooden office doors (bag 32)": ("2023-03-14-12-13-30_32", 60),
    "Entrance door and thermostat (bag 32)": ("2023-03-14-12-13-30_32", 4),
    "Curved hallway (bag 32)": ("2023-03-14-12-13-30_32", 18),
    "Office doors and card reader (bag 33)": ("2023-03-14-12-14-02_33", 18),
    "Handrail (bag 34)": ("2023-03-14-12-14-34_34", 12),
}


@dataclass(frozen=True)
class Camera:
    """Intrinsics of the rectified left image and the distance between the two cameras."""

    focal_px: float
    cx: float
    cy: float
    baseline_m: float


@dataclass(frozen=True)
class Matcher:
    num_disparities: int = 256
    block_size: int = 5
    uniqueness_ratio: int = 10


@dataclass(frozen=True)
class Reading:
    value_in: float
    sigma_in: float
    distance_m: float
    problem: str = ""  # non-empty when the click cannot be measured


def _stereo(matcher: Matcher):
    return replace(
        load_config().stereo,
        num_disparities=matcher.num_disparities,
        block_size=matcher.block_size,
        uniqueness_ratio=matcher.uniqueness_ratio,
    )


def sample_image(name: str) -> tuple[np.ndarray, Camera]:
    """The cam0 image of an ISEC sample and the rig's true calibration (spacing of cameras 0 and 2)."""
    cfg = load_config()
    stack = DepthStack(cfg, method="sgbm")
    cam_set = load_camera_set(cfg.path("cache"), *SAMPLES[name])
    K = stack.K_ref
    baseline = float(stack.rectifiers[2].rectify(cam_set).baseline_m)
    return RefUndistorter(stack.rig)(cam_set.images[0]), Camera(float(K[0, 0]), float(K[0, 2]), float(K[1, 2]), baseline)


def sample_depth(name: str, matcher: Matcher) -> tuple[DepthMap, Plane3D]:
    """The pipeline's own depth for a sample (all four camera pairs fused) and its pooled floor."""
    cfg = load_config()
    stack = DepthStack(replace(cfg, stereo=_stereo(matcher)), method="sgbm")
    depth = stack.depth(load_camera_set(cfg.path("cache"), *SAMPLES[name]))[0]
    return depth, VisionPipeline(cfg, "sgbm").pooled_floor()


def consistent_between(depth: DepthMap, first: tuple[float, float], second: tuple[float, float]) -> bool:
    """True if the depth between two points looks like one flat surface (inverse depth changes linearly along the line)."""
    t = np.linspace(0.0, 1.0, 40)
    u = np.clip((first[0] + t * (second[0] - first[0])).astype(int), 0, depth.shape[1] - 1)
    v = np.clip((first[1] + t * (second[1] - first[1])).astype(int), 0, depth.shape[0] - 1)
    z = depth.depth_m[v, u]
    ok = np.isfinite(z)
    if ok.mean() < 0.7:
        return False
    inverse = 1.0 / z[ok]
    line = np.polyval(np.polyfit(t[ok], inverse, 1), t[ok])
    return float(np.percentile(np.abs(inverse - line) / inverse, 90)) < 0.05


def _intrinsics(camera: Camera) -> np.ndarray:
    return np.array([[camera.focal_px, 0, camera.cx], [0, camera.focal_px, camera.cy], [0, 0, 1]], dtype=np.float64)


def compute_depth(left: np.ndarray, right: np.ndarray, camera: Camera, matcher: Matcher) -> DepthMap:
    """Depth of an already-rectified pair (matching points lie on the same image row)."""
    if left.shape != right.shape:
        raise ValueError("The left and right photos must be the same size.")
    if camera.focal_px <= 0 or camera.baseline_m <= 0:
        raise ValueError("Focal length and camera spacing must be greater than zero.")
    cfg = _stereo(matcher)
    K = _intrinsics(camera)
    p1 = np.hstack([K, np.zeros((3, 1))])
    p2 = p1.copy()
    p2[0, 3] = -camera.focal_px * camera.baseline_m
    pair = RectifiedPair(
        FrameRef("playground", 0, 0), CameraPair(0, 1), left, right, np.eye(3), np.eye(3), p1, p2, np.eye(4),
        camera.baseline_m, camera.focal_px,
    )
    return SgbmDepth(cfg, K)(pair)


def find_floor(depth: DepthMap) -> Plane3D | None:
    """Fit the floor in the lower part of the image; None if there is no clear floor."""
    return fit_floor(depth, load_config().floor)


def flat_floor(camera_height_m: float) -> Plane3D:
    """A level floor a known distance below a level camera, for when the fit fails."""
    return Plane3D(np.array([0.0, -1.0, 0.0]), camera_height_m, 0, 0.0, 0.0, "manual")


def _point(depth: DepthMap, u: float, v: float, half: int = 6) -> tuple[np.ndarray | None, float, str]:
    patch = roi_depth(depth, (int(u) - half, int(v) - half, int(u) + half + 1, int(v) + half + 1))
    if not patch.reliable:
        return None, 0.0, patch.why_not or "unreliable depth"
    xyz = backproject_points(np.array([[u, v]], dtype=np.float64), np.array([patch.z]), depth.K)[0]
    return xyz, patch.sigma, ""


def height_at(depth: DepthMap, floor: Plane3D, u: float, v: float) -> Reading:
    """Height of the clicked point above the floor."""
    xyz, sigma_z, problem = _point(depth, u, v)
    if xyz is None:
        return Reading(float("nan"), float("nan"), float("nan"), problem)
    z = float(xyz[2])
    along_ray = abs(float(floor.normal @ (xyz / z))) * sigma_z
    click = CLICK_SIGMA_PX * z / depth.K[0, 0]
    sigma = float(np.sqrt(along_ray**2 + click**2 + FLOOR_SIGMA_M**2))
    return Reading(float(floor.normal @ xyz + floor.d) * IN_PER_M, max(sigma * IN_PER_M, MIN_CLICK_SIGMA_IN), z)


def width_between(depth: DepthMap, first: tuple[float, float], second: tuple[float, float]) -> Reading:
    """Straight-line distance between two clicked points."""
    points = [_point(depth, *p, half=4) for p in (first, second)]
    for xyz, _, problem in points:
        if xyz is None:
            return Reading(float("nan"), float("nan"), float("nan"), problem)
    a, b = np.asarray(points[0][0]), np.asarray(points[1][0])
    length = float(np.linalg.norm(b - a))
    if length == 0:
        return Reading(float("nan"), float("nan"), float("nan"), "the two points are the same")
    direction = (b - a) / length
    variance = 0.0
    for xyz, sigma_z, _ in points:
        z = float(np.asarray(xyz)[2])
        variance += (float(direction @ (np.asarray(xyz) / z)) * sigma_z) ** 2 + (CLICK_SIGMA_PX * z / depth.K[0, 0]) ** 2
    sigma_in = max(float(np.sqrt(variance)) * IN_PER_M, MIN_CLICK_SIGMA_IN)
    return Reading(length * IN_PER_M, sigma_in, float((a[2] + b[2]) / 2))
