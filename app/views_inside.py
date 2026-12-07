"""Streamlit views: 'See inside' and 'Break calibration'."""

from __future__ import annotations

import streamlit as st
from checks import label
from inside import Error, HeightBench, stages
from playground import SAMPLES

MISSING = "Run `python scripts/extract_frames.py` first."
VERDICT = {"pass": "Pass", "fail": "Fail", "borderline": "Needs review", "no_rule": "No rule"}


@st.cache_resource(show_spinner="Computing every stage for this frame…", max_entries=5)
def _stages(bag: str, key: int):
    return stages(bag, key)


@st.cache_resource(show_spinner="Computing depth for the marked frames…")
def _bench():
    bench = HeightBench()
    return bench, bench.results(Error())


def see_inside() -> None:
    st.subheader("See inside")
    st.write("How five camera pictures become a height in inches.")
    name = st.selectbox("Frame", list(SAMPLES), key="inside_frame")
    try:
        s = _stages(*SAMPLES[name])
    except FileNotFoundError:
        st.error(MISSING, title="The ISEC frame cache is missing")
        return

    st.markdown("#### 1. Five cameras, one instant")
    for col, (cam, image) in zip(st.columns(len(s.cameras)), s.cameras.items()):
        col.image(image, caption=f"cam {cam}", alt=f"View from camera {cam}")

    cam = st.segmented_control(
        "Camera pair", list(s.baselines), default=2, format_func=lambda c: f"0 + {c}  ({100 * s.baselines[c]:.0f} cm apart)"
    ) or 2
    st.markdown("#### 2. Rectify")
    st.image(s.rectified[cam], alt="Left and right images after rectification, with guide lines")
    st.caption("After rectification, the same object sits on the same green line in both pictures, so matching only searches sideways.")

    st.markdown("#### 3. Depth from one pair, then all four fused")
    a, b = st.columns(2)
    a.image(s.pair_depth[cam], caption=f"pair 0 + {cam}: {s.coverage[cam]:.0%} of pixels", alt="Depth from one camera pair")
    b.image(s.fused, caption=f"all pairs fused: {s.fused_coverage:.0%} of pixels", alt="Fused depth from four camera pairs")
    st.caption("Red is near, blue is far, grey means no reliable match. Try the other pairs to see which sees near and far best.")

    st.markdown("#### 4. Find the floor")
    st.image(s.floor_overlay, alt="Camera image with floor pixels tinted green")
    st.caption(f"Green pixels lie within 4 cm of the floor plane. The camera is {s.camera_height_m:.2f} m above it.")

    st.markdown("#### 5. Height of every pixel")
    st.image(s.height_map, alt="Height above the floor for every pixel")
    st.caption("Dark purple is floor level, yellow is 2.5 m or higher. A thermostat's height is read straight from this.")


def break_calibration() -> None:
    st.subheader("Break the calibration")
    st.write("Give the system a slightly wrong camera description and watch every measured height respond.")
    try:
        bench, truth_run = _bench()
    except FileNotFoundError:
        st.error(MISSING, title="The ISEC frame cache is missing")
        return

    a, b = st.columns(2)
    baseline_pct = a.slider("Camera spacing error (%)", -5.0, 5.0, 0.0, 0.5)
    floor_cm = b.slider("Camera height error (cm)", -10, 10, 0, 1)
    with st.expander("Errors that mostly cancel out"):
        c, d = st.columns(2)
        focal_pct = c.slider("Focal length error (%)", -5.0, 5.0, 0.0, 0.5)
        cy_px = d.slider("Image centre error, vertical (px)", -20, 20, 0, 1)
        refit = st.toggle("Re-find the floor with the wrong values (what the real system does)", value=True)
    error = Error(focal_pct=focal_pct, baseline_pct=baseline_pct, cy_px=cy_px, floor_cm=floor_cm, refit_floor=refit)
    wrong_run = truth_run if error.is_zero else bench.results(error)

    rows, flipped = [], []
    for feature, real in truth_run.items():
        wrong = wrong_run.get(feature)
        if wrong is None:
            continue
        before, after = real.measured_verdict.value, wrong.measured_verdict.value
        if before != after:
            flipped.append(f"{label(feature)}: {VERDICT[before]} → {VERDICT[after]}")
        rows.append(
            {
                "Item": label(feature),
                "Real calibration (in)": round(real.estimate.value_in, 1),
                "Your calibration (in)": round(wrong.estimate.value_in, 1),
                "Change (in)": round(wrong.estimate.value_in - real.estimate.value_in, 1),
                "Tape (in)": real.truth.value_in,
                "Verdict now": VERDICT[after],
            }
        )
    st.dataframe(rows, hide_index=True)
    if error.focal_pct:
        st.info(
            "In stereo, a wrong focal length changes how far away things seem, but cancels out of up-and-down and sideways sizes "
            "measured from depth. So a level camera's heights hardly move.",
            title="Why focal length barely matters for heights",
        )
    if error.cy_px and refit:
        st.info(
            "The floor is found with the same wrong value, so it shifts along with the object. "
            "Switch the toggle off to see what happens without that protection.",
            title="Why the image centre does not matter here",
        )
    if error.is_zero:
        st.info("Everything is at the real calibration. Move a slider.", title="Try this")
    elif flipped:
        st.error("\n".join(f"- {f}" for f in flipped), title=f"{len(flipped)} verdict(s) changed")
    else:
        st.success("The numbers moved, but no verdict changed at this level of error.", title="Verdicts held")
    st.caption(
        "This re-runs the real measurement code on the marked height items, with the depth and floor recomputed for the wrong values. "
        "Widths are not included. Nothing is saved: your calibration files stay as they are."
    )
