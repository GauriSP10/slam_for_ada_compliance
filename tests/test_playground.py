"""The click-to-measure maths on a synthetic scene with a known answer."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from playground import IN_PER_M, flat_floor, height_at, width_between  # noqa: E402

from slam_for_ada.datatypes import CameraPair, DepthMap, DepthMethod, FrameRef  # noqa: E402

K = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])


def wall(z_m: float) -> DepthMap:
    """A flat wall facing the camera, z_m away."""
    return DepthMap(FrameRef("t", 0, 0), 0, K, np.full((480, 640), z_m, np.float32), DepthMethod.SGBM, (CameraPair(0, 1),))


def test_height_of_a_point_on_a_wall():
    depth = wall(2.0)
    reading = height_at(depth, flat_floor(1.2), 320, 240)  # the principal point is at camera height
    assert reading.problem == ""
    assert reading.value_in == pytest.approx(1.2 * IN_PER_M, abs=0.05)
    assert reading.sigma_in > 0


def test_width_between_two_points():
    reading = width_between(wall(2.0), (120, 240), (520, 240))  # 400 px at 2 m with f=800 is 1 m
    assert reading.value_in == pytest.approx(IN_PER_M, abs=0.05)


def test_no_depth_is_refused():
    depth = wall(np.nan)
    assert height_at(depth, flat_floor(1.2), 320, 240).problem


def test_spacing_error_scales_depth_and_zero_error_leaves_floor():
    from inside import Error, distort_depth, distort_floor

    assert np.nanmedian(distort_depth(wall(2.0), Error(baseline_pct=5)).depth_m) == pytest.approx(2.1)
    floor = flat_floor(1.2)
    same = distort_floor(floor, K, Error())
    assert same.d == pytest.approx(1.2)
    assert same.normal == pytest.approx(floor.normal)
    # every length scales with the camera spacing, including the camera's height above the floor
    assert distort_floor(floor, K, Error(baseline_pct=5)).d == pytest.approx(1.26)
