"""The two interactive views: measure from your own stereo pair, and the pass/fail lab."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st
import yaml
from checks import label, limit_text
from inside import Error, depth_picture, distort_depth, distort_floor
from playground import (
    SAMPLES,
    Camera,
    Matcher,
    compute_depth,
    consistent_between,
    find_floor,
    flat_floor,
    height_at,
    sample_depth,
    sample_image,
    width_between,
)
from streamlit_image_coordinates import streamlit_image_coordinates

from slam_for_ada.ada.evaluate import measured_verdict
from slam_for_ada.ada.rules import load_rules
from slam_for_ada.config import load_config
from slam_for_ada.datatypes import AdaRule

MAX_WIDTH = 1280
WIDTH_KINDS = ("door_width", "hallway_width", "protrusion")


# ----------------------------------------------------------------------------- shared: rule controls and verdict
def rule_controls(prefix: str) -> AdaRule:
    """Pick an ADA rule, then tune its limits and the 'not sure' band."""
    rules = {r.id: r for r in load_rules(load_config().path("rules"))}
    rule_id = st.selectbox("What are you checking?", list(rules), format_func=label, key=f"{prefix}_rule")
    base = rules[rule_id]
    st.caption(f"ADA standard: {limit_text(base).removeprefix('Required: ')}")
    cols = st.columns(3)
    low = high = None
    if base.min_in is not None:
        low = cols[0].number_input("Minimum (in)", value=float(base.min_in), step=0.5, key=f"{prefix}_min_{rule_id}")
    if base.max_in is not None:
        high = cols[1].number_input("Maximum (in)", value=float(base.max_in), step=0.5, key=f"{prefix}_max_{rule_id}")
    sigmas = cols[2].slider("Caution (× uncertainty)", 0.0, 4.0, float(base.borderline_sigmas), 0.5, key=f"{prefix}_k_{rule_id}")
    if low != base.min_in or high != base.max_in:
        st.caption(":orange-badge[Experiment] These limits differ from the ADA standard.")
    return AdaRule(base.id, base.kind, base.applies_to, low, high, sigmas, base.citation, base.verification, base.note)


def show_verdict(value: float, sigma: float, rule: AdaRule) -> None:
    verdict = measured_verdict(value, sigma, rule).value
    band = rule.borderline_sigmas * sigma
    text = f"{value:.1f} ± {sigma:.1f} in. With caution, the value could be {value - band:.1f} to {value + band:.1f} in."
    if verdict == "pass":
        st.success(text, title="PASS: the whole range is inside the limits", icon=":material/check_circle:")
    elif verdict == "fail":
        st.error(text, title="FAIL: the whole range is outside the limits", icon=":material/cancel:")
    else:
        st.warning(text, title="NEEDS REVIEW: the range crosses a limit", icon=":material/help:")
    st.html(number_line(value, band, rule))


def number_line(value: float, band: float, rule: AdaRule) -> str:
    """Allowed range in green, the measurement and its band on top."""
    marks = [x for x in (rule.min_in, rule.max_in, value - band, value + band) if x is not None]
    low, high = min(marks) - 6, max(marks) + 6

    def pct(x: float) -> float:
        return 100 * (min(max(x, low), high) - low) / (high - low)

    start = pct(rule.min_in) if rule.min_in is not None else 0
    end = pct(rule.max_in) if rule.max_in is not None else 100
    ticks = "".join(
        f'<span style="position:absolute;left:{pct(x)}%;top:34px;transform:translateX(-50%);font-size:12px">{x:g}</span>'
        for x in (rule.min_in, rule.max_in)
        if x is not None
    )
    return (
        '<div style="position:relative;height:56px;margin:6px 0">'
        '<div style="position:absolute;left:0;right:0;top:20px;height:4px;background:rgba(128,140,150,.35)"></div>'
        f'<div style="position:absolute;left:{start}%;width:{max(end - start, 0)}%;top:12px;height:20px;'
        'background:rgba(31,138,76,.28)"></div>'
        f'<div style="position:absolute;left:{pct(value - band)}%;width:{max(pct(value + band) - pct(value - band), 0.4)}%;'
        'top:16px;height:12px;background:rgba(200,16,46,.45)"></div>'
        f'<div style="position:absolute;left:{pct(value)}%;top:14px;width:16px;height:16px;border-radius:50%;'
        'background:#C8102E;transform:translateX(-50%)"></div>'
        f"{ticks}</div>"
        '<div style="font-size:12px;opacity:.7">Green: allowed. Red dot: measurement. Red bar: how unsure it is.</div>'
    )


# ----------------------------------------------------------------------------- view: pass or fail lab
def lab() -> None:
    st.subheader("Pass or fail lab")
    st.write("Move the sliders to see how a verdict is decided. No camera involved.")
    rule = rule_controls("lab")
    anchor = rule.min_in if rule.min_in is not None else rule.max_in
    value = st.slider("Measured value (in)", 0.0, float(max(96.0, anchor * 2)), float(anchor + 1.0), 0.1, key=f"lab_v_{rule.id}")
    sigma = st.slider("Measurement uncertainty, ± (in)", 0.0, 6.0, 0.8, 0.1)
    show_verdict(value, sigma, rule)
    st.info(
        "A value can be inside the limits and still need review: if the uncertainty is large, the system cannot be sure. "
        "A more precise camera setup turns 'needs review' into pass or fail.",
        title="Try this",
    )


# ----------------------------------------------------------------------------- view: measure your own
def _decode(upload) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{upload.name} is not a readable image.")
    return image


@st.cache_data(show_spinner="Loading the sample frame…")
def _sample(name: str):
    return sample_image(name)


@st.cache_resource(show_spinner="Fusing depth from four camera pairs…", max_entries=12)
def _sample_depth(name: str, matcher: Matcher):
    return sample_depth(name, matcher)


@st.cache_data(show_spinner="Computing depth…", max_entries=12)
def _depth(left: np.ndarray, right: np.ndarray, camera: Camera, matcher: Matcher):
    depth = compute_depth(left, right, camera, matcher)
    return depth, find_floor(depth)


def _inputs() -> tuple[np.ndarray, np.ndarray | None, Camera, str, Camera | None] | None:
    """(left, right, camera, id of this image, the true camera when known). ISEC samples have no ``right`` image."""
    st.markdown("#### 1. Choose photos")
    source = st.radio("Photos", ["ISEC sample", "Upload my own"], horizontal=True, label_visibility="collapsed")
    if source == "ISEC sample":
        name = st.selectbox("Sample", list(SAMPLES))
        try:
            left, true_camera = _sample(name)
            right = None
        except FileNotFoundError:
            st.error("Run `python scripts/extract_frames.py` first.", title="The ISEC frame cache is missing")
            return None
        defaults, key, scale = true_camera, name, 1.0
    else:
        st.caption(
            "Upload a **rectified** stereo pair: two photos taken at the same instant, with matching points on the same row "
            "(stereo cameras such as the ZED can export this). Results on other cameras are experimental."
        )
        a, b = st.columns(2)
        left_file = a.file_uploader("Left photo", type=["png", "jpg", "jpeg"])
        right_file = b.file_uploader("Right photo", type=["png", "jpg", "jpeg"])
        calibration = st.file_uploader("Calibration (optional YAML or JSON with fx, cx, cy, baseline_m)", type=["yaml", "yml", "json"])
        if not left_file or not right_file:
            return None
        left, right = _decode(left_file), _decode(right_file)
        if left.shape != right.shape:
            raise ValueError("The left and right photos must be the same size.")
        h, w = left.shape[:2]
        values = yaml.safe_load(calibration.getvalue()) if calibration else {}
        if not isinstance(values, dict):
            raise ValueError("The calibration file must contain fx, cx, cy and baseline_m.")
        scale = min(1.0, MAX_WIDTH / w)  # shrinking the photos shrinks the pixel quantities with them
        if scale < 1.0:
            size = (round(w * scale), round(h * scale))
            left, right = cv2.resize(left, size, interpolation=cv2.INTER_AREA), cv2.resize(right, size, interpolation=cv2.INTER_AREA)
        defaults = Camera(
            float(values.get("fx", 0.9 * w)), float(values.get("cx", w / 2)), float(values.get("cy", h / 2)),
            float(values.get("baseline_m", 0.12)),
        )
        true_camera, key = None, f"{left_file.name}-{right_file.name}"
        if not calibration:
            st.warning("No calibration file: enter your camera's real values below, or the inches will be wrong.")

    with st.expander("Camera calibration (change it and watch the measurement move)"):
        c1, c2, c3, c4 = st.columns(4)
        focal = c1.number_input("Focal length (px)", value=round(defaults.focal_px, 1), step=5.0, key=f"f_{key}")
        cx = c2.number_input(
            "Centre x (px)", value=round(defaults.cx, 1), step=1.0, key=f"cx_{key}", disabled=true_camera is not None
        )
        cy = c3.number_input("Centre y (px)", value=round(defaults.cy, 1), step=1.0, key=f"cy_{key}")
        base = c4.number_input("Spacing (m)", value=round(defaults.baseline_m, 4), step=0.005, format="%.4f", key=f"b_{key}")
        if source == "Upload my own":
            st.caption("Enter values for the original photo size." if scale < 1.0 else "Values are in pixels of the photo.")
    camera = Camera(focal * scale, cx * scale, cy * scale, base)
    return left, right, camera, key, true_camera


def _rounded(camera: Camera) -> Camera:
    """The calibration as the input boxes show it, so untouched boxes count as 'no change'."""
    return Camera(round(camera.focal_px, 1), round(camera.cx, 1), round(camera.cy, 1), round(camera.baseline_m, 4))


def measure() -> None:
    st.subheader("Measure your own")
    try:
        inputs = _inputs()
        if inputs is None:
            return
        left, right, camera, key, true_camera = inputs

        with st.expander("Matcher settings"):
            m1, m2, m3 = st.columns(3)
            matcher = Matcher(
                m1.select_slider("Search range (px)", [64, 128, 192, 256, 320], 256),
                m2.select_slider("Block size", [3, 5, 7, 9, 11], 5),
                m3.slider("Strictness", 0, 25, 10),
            )
            nearest = camera.focal_px * camera.baseline_m / (matcher.num_disparities - 1)
            if true_camera is None:
                st.caption(f"Nothing closer than about {nearest:.2f} m can be measured with this search range.")

        st.markdown("#### 2. Choose what to check")
        rule = rule_controls("measure")
        error = Error()
        if true_camera is None:
            depth, floor = _depth(left, right, camera, matcher)
        else:
            real_depth, real_floor = _sample_depth(key, matcher)
            shown = _rounded(true_camera)
            error = Error(
                focal_pct=100 * (camera.focal_px / shown.focal_px - 1),
                baseline_pct=100 * (camera.baseline_m / shown.baseline_m - 1),
                cy_px=camera.cy - shown.cy,
            )
            depth = real_depth if error.is_zero else distort_depth(real_depth, error)
            floor = real_floor if error.is_zero else distort_floor(real_floor, real_depth.K, error)
    except (ValueError, yaml.YAMLError, TypeError) as exc:
        st.error(str(exc), title="Cannot use these inputs")
        return

    needs_two = rule.kind.value in WIDTH_KINDS
    if not needs_two:
        manual = st.toggle("Set the camera height by hand", value=floor is None, key=f"manual_{key}")
        if manual:
            floor = flat_floor(st.number_input("Camera height above the floor (m)", 0.1, 5.0, 1.27, 0.01))
            st.caption("Assumes the camera is level.")
        elif floor is None:
            st.error("No clear floor in this photo. Set the camera height by hand.", title="Floor not found")
            return
        else:
            st.caption(f"Floor found: the camera is {floor.d:.2f} m above it.")

    clicks_key = f"clicks_{key}_{needs_two}"
    clicks: list[tuple[float, float]] = st.session_state.setdefault(clicks_key, [])
    st.markdown("#### 3. Click on the photo")
    st.markdown("**Click the two edges** (just inside each one)." if needs_two else "**Click the point** to measure its height.")

    view = st.segmented_control("Show", ["Photo", "Depth"], default="Photo", key=f"view_{key}")
    canvas = depth_picture(depth.depth_m) if view == "Depth" else cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    canvas = canvas.copy()
    for u, v in clicks:
        cv2.circle(canvas, (int(u), int(v)), 7, (255, 255, 255), -1)
        cv2.circle(canvas, (int(u), int(v)), 5, (200, 16, 46), -1)
    if needs_two and len(clicks) == 2:
        cv2.line(canvas, tuple(map(int, clicks[0])), tuple(map(int, clicks[1])), (200, 16, 46), 2)

    click = streamlit_image_coordinates(canvas, key=f"img_{key}_{needs_two}", use_column_width="always")
    if click:
        stamp = (click["x"], click["y"], click.get("unix_time"))
        if st.session_state.get(clicks_key + "_last") != stamp:
            st.session_state[clicks_key + "_last"] = stamp
            point = (click["x"] * left.shape[1] / click["width"], click["y"] * left.shape[0] / click["height"])
            limit = 2 if needs_two else 1
            st.session_state[clicks_key] = [point] if len(clicks) >= limit else [*clicks, point]
            st.rerun()
    if st.button("Clear points", icon=":material/restart_alt:", disabled=not clicks):
        st.session_state[clicks_key] = []
        st.rerun()

    if len(clicks) < (2 if needs_two else 1):
        return

    def read(depth_map, ground):
        return width_between(depth_map, clicks[0], clicks[1]) if needs_two else height_at(depth_map, ground, *clicks[0])

    reading = read(depth, floor)
    if reading.problem:
        st.error(f"{reading.problem}. Try a textured spot; glass, shiny metal and blank walls often fail.", title="Can't measure here")
        return
    suspicious = (
        true_camera is None and needs_two and rule.kind.value == "door_width" and not consistent_between(depth, *clicks[:2])
    )
    if suspicious:
        st.warning(
            f"Measured {reading.value_in:.1f} in, but the depth between your points does not look like one flat surface. "
            "Check the Depth view or click somewhere with more texture.",
            title="NEEDS REVIEW: depth is inconsistent",
        )
    else:
        show_verdict(reading.value_in, reading.sigma_in, rule)
    st.caption(f"About {reading.distance_m:.1f} m from the camera. There is no tape measurement for a clicked point, so it is unverified.")
    if true_camera is None:
        st.caption("An upload is a single camera pair, which can match plain or striped surfaces wrongly. Treat results as experimental.")

    if not error.is_zero:
        original = read(real_depth, floor if floor.source == "manual" else real_floor)
        if not original.problem:
            st.metric(
                "Effect of your calibration change",
                f"{reading.value_in:.1f} in",
                f"{reading.value_in - original.value_in:+.1f} in vs the real calibration ({original.value_in:.1f} in)",
                delta_color="off",
                border=True,
            )
