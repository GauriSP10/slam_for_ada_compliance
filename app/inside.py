"""Logic behind 'See inside' and 'Break calibration'. No Streamlit in here, so it can be tested on its own."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from slam_for_ada.ada.rules import load_rules
from slam_for_ada.config import load_config
from slam_for_ada.dataio.annotations import load_annotations
from slam_for_ada.dataio.frame_cache import load_camera_set
from slam_for_ada.datatypes import DepthMap, Plane3D
from slam_for_ada.eval.ground_truth import load_ground_truth
from slam_for_ada.eval.minimal_scorer import score
from slam_for_ada.fusion import fuse_observations
from slam_for_ada.pipeline import VisionPipeline


@dataclass(frozen=True)
class Error:
    """A deliberate calibration mistake."""

    focal_pct: float = 0.0
    baseline_pct: float = 0.0
    cy_px: float = 0.0
    floor_cm: float = 0.0
    refit_floor: bool = True  # False: the floor stays as first measured, so the mistake cannot cancel out

    @property
    def is_zero(self) -> bool:
        return not any((self.focal_pct, self.baseline_pct, self.cy_px, self.floor_cm))


def _wrong_intrinsics(K: np.ndarray, error: Error) -> np.ndarray:
    wrong = np.array(K, dtype=np.float64)
    wrong[0, 0] *= 1 + error.focal_pct / 100
    wrong[1, 1] *= 1 + error.focal_pct / 100
    wrong[1, 2] += error.cy_px
    return wrong


def _depth_scale(error: Error) -> float:
    return (1 + error.focal_pct / 100) * (1 + error.baseline_pct / 100)  # Z = f * B / disparity


def distort_depth(depth: DepthMap, error: Error) -> DepthMap:
    """The depth map the system would have produced had it believed the wrong calibration."""
    scale = _depth_scale(error)
    sigma = None if depth.sigma_m is None else depth.sigma_m * scale
    return replace(depth, K=_wrong_intrinsics(depth.K, error), depth_m=depth.depth_m * scale, sigma_m=sigma)


def distort_floor(floor: Plane3D, K: np.ndarray, error: Error) -> Plane3D:
    """The floor the system would have fitted with the wrong calibration, plus any camera-height mistake."""
    if not error.refit_floor:
        return replace(floor, d=floor.d + error.floor_cm / 100)
    wrong_K = _wrong_intrinsics(K, error)
    n = np.asarray(floor.normal, dtype=np.float64)
    # three points on the true floor, in front of and below the camera
    points = np.array([[x, (-floor.d - n[0] * x - n[2] * z) / n[1], z] for x, z in ((-1.0, 2.0), (1.0, 2.0), (0.0, 5.0))])
    z = points[:, 2]
    uv = (K @ points.T).T[:, :2] / z[:, None]
    z_wrong = z * _depth_scale(error)
    moved = np.column_stack(
        [
            (uv[:, 0] - wrong_K[0, 2]) * z_wrong / wrong_K[0, 0],
            (uv[:, 1] - wrong_K[1, 2]) * z_wrong / wrong_K[1, 1],
            z_wrong,
        ]
    )
    normal = np.cross(moved[1] - moved[0], moved[2] - moved[0])
    normal /= np.linalg.norm(normal)
    if normal @ n < 0:
        normal = -normal
    return replace(floor, normal=normal, d=float(-normal @ moved[0]) + error.floor_cm / 100)


class HeightBench:
    """Every annotated height, with its depth computed once so calibration mistakes can be tried instantly."""

    def __init__(self) -> None:
        cfg = load_config()
        self.rules = load_rules(cfg.path("rules"))
        self.truths = load_ground_truth(cfg.path("ground_truth"))
        self.pipe = VisionPipeline(cfg, "sgbm")
        self.floor = self.pipe.pooled_floor()
        annotations = [a for a in load_annotations(cfg.path("annotations"), cfg.path("bags")) if "point_px" in a.geometry]
        frames: dict[tuple[str, int], tuple] = {}
        self.items = []
        for ann in annotations:
            key = (ann.bag, ann.key)
            if key not in frames:
                cam_set = load_camera_set(cfg.path("cache"), *key)
                frames[key] = (cam_set, self.pipe.stack.depth(cam_set)[0])
            self.items.append((ann, *frames[key]))

    def results(self, error: Error) -> dict:
        """Feature id -> scored result, measured by the real pipeline code under this calibration mistake."""
        measurements = []
        for ann, cam_set, depth in self.items:
            wrong = depth if error.is_zero else distort_depth(depth, error)
            floor = self.floor if error.is_zero else distort_floor(self.floor, depth.K, error)
            measurements += self.pipe.measure(ann, cam_set, wrong, floor)
        return {r.truth.id: r for r in score(fuse_observations(measurements), self.truths, self.rules)}


# ----------------------------------------------------------------------------- see inside
def depth_picture(depth_m: np.ndarray) -> np.ndarray:
    """RGB depth: red near, blue far, grey where there is no depth."""
    near_far = np.clip((depth_m - 0.5) / 7.5, 0, 1)
    colour = cv2.applyColorMap((255 * (1 - np.nan_to_num(near_far))).astype(np.uint8), cv2.COLORMAP_TURBO)
    colour[~np.isfinite(depth_m)] = (60, 60, 60)
    return cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)


def heights_above(depth: DepthMap, floor: Plane3D) -> np.ndarray:
    """Height above the floor of every pixel, in metres."""
    h, w = depth.depth_m.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    K, z = depth.K, depth.depth_m
    xyz = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1)
    return xyz @ np.asarray(floor.normal) + floor.d


@dataclass(frozen=True)
class Stages:
    cameras: dict[int, np.ndarray]  # RGB
    rectified: dict[int, np.ndarray]  # right camera id -> rectified left|right with guide lines, RGB
    baselines: dict[int, float]
    pair_depth: dict[int, np.ndarray]
    coverage: dict[int, float]
    fused: np.ndarray
    fused_coverage: float
    floor_overlay: np.ndarray
    height_map: np.ndarray
    camera_height_m: float


def stages(bag: str, key: int) -> Stages:
    """Every intermediate picture for one frame."""
    cfg = load_config()
    pipe = VisionPipeline(cfg, "sgbm")
    floor = pipe.pooled_floor()
    cam_set = load_camera_set(cfg.path("cache"), bag, key)
    fused, _ = pipe.stack.depth(cam_set)
    rectified, baselines, pair_depth, coverage = {}, {}, {}, {}
    for cam, rectifier in pipe.stack.rectifiers.items():
        pair = rectifier.rectify(cam_set)
        joined = cv2.cvtColor(np.hstack([pair.left, pair.right]), cv2.COLOR_BGR2RGB)
        for y in range(40, joined.shape[0], 60):
            cv2.line(joined, (0, y), (joined.shape[1], y), (0, 220, 0), 1)
        depth = pipe.stack.estimator(pair)
        rectified[cam], baselines[cam] = joined, float(pair.baseline_m)
        pair_depth[cam] = depth_picture(depth.depth_m)
        coverage[cam] = float(np.isfinite(depth.depth_m).mean())

    image = cv2.cvtColor(pipe.undistort(cam_set.images[0]), cv2.COLOR_BGR2RGB)
    height = heights_above(fused, floor)
    overlay = image.copy()
    on_floor = np.abs(height) < 0.04
    overlay[on_floor] = (0.4 * overlay[on_floor] + 0.6 * np.array([40, 200, 90])).astype(np.uint8)

    scaled = (255 * np.clip(np.nan_to_num(height) / 2.5, 0, 1)).astype(np.uint8)
    height_map = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    height_map[~np.isfinite(height)] = (60, 60, 60)

    cameras = {c: cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for c, im in sorted(cam_set.images.items())}
    return Stages(
        cameras, rectified, baselines, pair_depth, coverage, depth_picture(fused.depth_m),
        float(np.isfinite(fused.depth_m).mean()), overlay, height_map, float(floor.d),
    )
