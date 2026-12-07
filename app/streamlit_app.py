"""Streamlit front end for the ADA compliance pipeline.

Usage (from the project root): python -m streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import csv
import html
import io

# isort: off
import _bootstrap  # noqa: F401  (must come first)

# isort: on
import about
import streamlit as st
import views
import views_inside
from checks import label, run_checks

from slam_for_ada.config import load_config

ICON = {"pass": "", "info": "", "fail": "✕", "borderline": "?", "no_rule": "–", "unmeasured": "–"}
TAG = {"pass": "PASS", "fail": "FAIL", "borderline": "NEEDS REVIEW", "no_rule": "NO RULE", "unmeasured": "NOT MEASURED"}

# The vertical checklist with its dotted connector has no native Streamlit equivalent, hence this small stylesheet.
CHECKLIST_CSS = """
<style>
.ada{list-style:none;margin:0;padding:0}
.ada li{display:grid;grid-template-columns:36px 1fr;gap:14px;position:relative;padding:0 0 22px;margin:0}
.ada li::before{content:"";position:absolute;left:17px;top:36px;bottom:0;border-left:3px dotted rgba(128,140,150,.45)}
.ada li:last-child::before{display:none}
.ada li.done::before{border-left-color:#1f8a4c}
.ada li.running::before{border:0;width:3px;background:repeating-linear-gradient(to bottom,#C8102E 0 3px,transparent 3px 8px);
  animation:march .5s linear infinite}
@keyframes march{to{background-position:0 8px}}
.ada .dot{width:36px;height:36px;border-radius:50%;border:2px dashed rgba(128,140,150,.55);display:grid;
  place-items:center;font-weight:700;color:#fff}
.ada .running .dot{border:3px solid rgba(128,140,150,.35);border-top-color:#C8102E;animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.ada .done .dot{border:0}
.ada .pass .dot,.ada .info .dot{background:#1f8a4c}.ada .fail .dot{background:#c43d3d}.ada .borderline .dot{background:#b97800}
.ada .no_rule .dot,.ada .unmeasured .dot{background:#78848c}
/* the tick is drawn, not typed, so it looks the same in every browser */
.ada .pass .dot::after,.ada .info .dot::after{content:"";width:8px;height:16px;border:solid #fff;border-width:0 3.5px 3.5px 0;
  border-radius:2px;transform:translateY(-2px) rotate(45deg)}
.ada .title{font-weight:600;padding-top:6px}
.ada .waiting .title{opacity:.55;font-weight:400}
.ada .tag{font-size:.7rem;font-weight:700;border:1.5px solid currentColor;border-radius:999px;padding:0 8px;margin-left:10px}
.ada .pass .tag{color:#1f8a4c}.ada .fail .tag{color:#c43d3d}.ada .borderline .tag{color:#b97800}
.ada .small{opacity:.65;font-size:.85rem}
@media (prefers-reduced-motion:reduce){.ada *,.ada li::before{animation:none!important}}
</style>
"""


def checklist_html(steps: list[dict], state: dict[str, dict]) -> str:
    items = []
    for step in steps:
        info = state.get(step["id"], {})
        status = info.get("status")
        css = "waiting" if not info else "running" if info.get("running") else f"done {status}"
        tag = f'<span class="tag">{TAG[status]}</span>' if status in TAG else ""
        lines = "".join(
            f'<div class="{cls}">{html.escape(info[key])}</div>'
            for key, cls in (("detail", ""), ("limit", "small"), ("tape", "small"))
            if info.get(key)
        )
        items.append(
            f'<li class="{css}"><div class="dot">{ICON.get(status, "")}</div>'
            f'<div><div class="title">{html.escape(step["title"])}{tag}</div>{lines}</div></li>'
        )
    return CHECKLIST_CSS + f'<ul class="ada">{"".join(items)}</ul>'


def summary(result: dict) -> None:
    st.subheader("Summary")
    counts = result["counts"]
    cards = [("pass", "Pass"), ("fail", "Fail"), ("borderline", "Needs review"), ("no_rule", "No rule")]
    for col, (key, name) in zip(st.columns(4), cards):
        col.metric(name, counts[key], border=True)
    if result["attention"]:
        st.warning("\n".join(f"- {item}" for item in result["attention"]), title="Needs attention")
    st.caption(
        f"{result['checked']} items checked. {result['not_checked']} other tape-measured items were not checked "
        "because they are not marked in the camera footage."
    )
    if result["rows"]:
        st.dataframe(result["rows"], hide_index=True)
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
        st.download_button("Download results (CSV)", buffer.getvalue(), "ada_results.csv", "text/csv", icon=":material/download:")
        photos = sorted((load_config().path("outputs") / "overlays").glob("*.jpg"))
        if photos:
            with st.expander("See what was measured"):
                names = {p.stem: p for p in photos}
                pick = st.selectbox("Picture", list(names), format_func=lambda s: label(s.split("__")[0]) + f" ({s.split('__')[1]})")
                st.image(str(names[pick]), alt=f"Measurement overlay for {label(pick.split('__')[0])}")


def run(list_slot, progress_slot) -> None:
    steps, state, finished = [], {}, 0
    try:
        for event in run_checks():
            if event["type"] == "plan":
                steps = event["steps"]
            elif event["type"] == "start":
                state[event["id"]] = {"running": True}
            elif event["type"] == "done":
                state[event["id"]] = event
                finished += 1
            else:
                st.session_state.result = event
            list_slot.html(checklist_html(steps, state))
            progress_slot.progress(finished / max(1, len(steps)), text=f"{finished} of {len(steps)} steps done")
        st.session_state.checklist = (steps, state)
    except FileNotFoundError as exc:
        st.error(f"{exc}\n\nBuild the frame cache first: `python scripts/extract_frames.py`", title="Camera data not found")
    finally:
        progress_slot.empty()


def compliance() -> None:
    clicked = st.button("Run pipeline", type="primary", icon=":material/play_arrow:", width="stretch")
    progress_slot, list_slot = st.empty(), st.empty()
    if clicked:
        st.session_state.pop("result", None)
        st.session_state.pop("checklist", None)
        run(list_slot, progress_slot)
    elif "checklist" in st.session_state:
        list_slot.html(checklist_html(*st.session_state.checklist))
    if "result" in st.session_state:
        summary(st.session_state.result)


DEFAULT = "Compliance check"
SHORT = {DEFAULT: "Check", "Measure your own": "Measure", "Break calibration": "Calibration", "Pass or fail lab": "Lab"}
PAGES = {  # name: (icon, what to do there, view)
    DEFAULT: (":material/checklist:", "Press **Run pipeline** to check every marked item on ISEC's 4th floor.", compliance),
    "Measure your own": (":material/straighten:", "Pick photos, choose what to check, then click on the picture.", views.measure),
    "See inside": (":material/visibility:", "Follow one frame from five cameras to a height in inches.", views_inside.see_inside),
    "Break calibration": (":material/tune:", "Move a slider and watch measurements and verdicts change.", views_inside.break_calibration),
    "Pass or fail lab": (":material/science:", "Learn why a measurement passes, fails or needs review.", views.lab),
    "About": (":material/apartment:", "The building we tested in and the ADA limits we check.", about.about),
}


def main() -> None:
    st.set_page_config(
        page_title="SLAM for ADA Compliance", page_icon=":material/view_in_ar:", layout="centered", initial_sidebar_state="expanded"
    )
    about.sidebar()
    about.problem()
    st.divider()
    st.subheader("Explore the pipeline", anchor=False)
    choice = st.segmented_control(
        "View",
        list(PAGES),
        default=DEFAULT,
        format_func=lambda n: f"{PAGES[n][0]} {SHORT.get(n, n)}",
        label_visibility="collapsed",
        width="stretch",
    )
    _, how, view = PAGES[choice or DEFAULT]
    st.info(how, icon=":material/lightbulb:")
    view()
    st.divider()
    st.caption(about.DISCLAIMER)


main()
