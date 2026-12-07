"""Side panel, problem statement and the 'About' view. Figures below carry their sources; keep them together."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import yaml
from checks import label, limit_text

from slam_for_ada.ada.rules import load_rules
from slam_for_ada.config import load_config

LOGO = Path(__file__).resolve().parent / "assets" / "northeastern_logo.png"
COURSE = "EECE5554, Robotics Sensing & Navigation"
CONTACTS = Path(__file__).resolve().parent / "contacts.yaml"  # optional "name: email" pairs, kept out of git
PROFESSOR = ""  # shown in the side panel once filled in
TEAM = ["Gauri Prabhakar", "Rukmini Menon", "Kwadwo Yeboah-Asare", "Obaid Uddin Syed"]
PIPELINE = ["Five cameras", "Stereo depth", "Find the floor", "Measure", "ADA verdict"]
DISCLAIMER = (
    "This is a student course project and its results may be wrong. It is not a legal ADA inspection or professional advice. "
    "Do not rely on it for compliance, safety or accessibility decisions; have a qualified inspector verify."
)

CDC = "https://www.cdc.gov/disability-and-health/about/index.html"
CDC_TYPES = "https://www.cdc.gov/disability-and-health/articles-documents/disability-impacts-all-of-us-infographic.html"
ISEC_PAGE = "https://en.wikipedia.org/wiki/Interdisciplinary_Science_and_Engineering_Complex"
VA_AUDIT = (
    "https://osig.virginia.gov/media/governorvirginiagov/office-of-the-state-inspector-general/pdf/"
    "OSIG-Final-Report---State-Operated-Facilities-ADA-Compliance.pdf"
)
MAPS = "https://maps.app.goo.gl/SGbTovsQkoV3A52f9"
GITHUB = "https://github.com/GauriSP10/slam_for_ada_compliance"
ADA_2010 = "https://www.ada.gov/law-and-regs/design-standards/2010-stds/"


def about() -> None:
    st.subheader("The building: ISEC")
    st.markdown(
        "Northeastern's **Interdisciplinary Science and Engineering Complex** opened in April 2017. It is a six-storey, "
        f"234,000 sq ft research, laboratory and classroom building designed by Payette ([source]({ISEC_PAGE})). "
        "We evaluate on its 4th floor, where we have tape measurements to compare against."
    )
    st.markdown(f":material/location_on: [Open ISEC in Google Maps]({MAPS})")

    st.subheader("The checklist we test against")
    st.markdown(
        f"Limits come from the [2010 ADA Standards for Accessible Design]({ADA_2010}). The *ADA Checklist for Existing Facilities* "
        "(Institute for Human Centered Design), cited in our proposal, is built on the same standards."
    )
    st.dataframe(
        [
            {
                "Check": label(r.id),
                "Required": limit_text(r).removeprefix("Required: ").split(" (")[0],
                "ADA section": (r.citation or "").removeprefix("ADA 2010 ").split(" (")[0],
            }
            for r in load_rules(load_config().path("rules"))
        ],
        hide_index=True,
    )
    st.caption(
        "Camera frames: NUFR-M3F dataset, Kaveti et al., IEEE CASE 2023, doi:10.1109/CASE56687.2023.10260618; "
        "people and name plates are blurred in the published copies. "
        "These are the rules the project encodes; only some of them apply to items marked in the camera footage. "
        "This is a screening aid, not a legal inspection, and Massachusetts 521 CMR is not modelled."
    )


def _name_tags(names: list[str]) -> str:
    """Red tags, each linking to that person's email when the local contacts file lists one."""
    emails = yaml.safe_load(CONTACTS.read_text(encoding="utf-8")) if CONTACTS.exists() else {}
    tags = (f":red-badge[{name}]" if name not in emails else f"[:red-badge[{name}]](mailto:{emails[name]})" for name in names)
    return " ".join(tags)


def sidebar() -> None:
    with st.sidebar:
        if LOGO.exists():
            st.image(str(LOGO), width=180, alt="Northeastern University")
        else:
            st.markdown("**Northeastern University**")
        st.header("Stereo visual SLAM for ADA compliance")
        st.markdown(":orange-badge[Student Project]")
        st.markdown(f"**Course:** {COURSE}")
        if PROFESSOR:
            st.markdown(f"**Professor:** {PROFESSOR}")
        with st.container(border=True):
            st.caption("TEAM")
            for row in (TEAM[:2], TEAM[2:]):  # two names per line
                st.markdown(_name_tags(row))
        with st.container(border=True):
            st.caption("STANDARD")
            st.markdown(f"[2010 ADA Standards for Accessible Design]({ADA_2010})")
        with st.container(border=True):
            st.caption("TEST SITE")
            st.markdown(f"[ISEC, 4th floor, Northeastern University]({MAPS})")
        with st.container(border=True):
            st.caption("CODE")
            st.markdown(f":material/code: [GitHub repository]({GITHUB})")


def _cards(figures: list[tuple[str, str, str]]) -> None:
    """Big number, what it means, then the underlying count on its own line."""
    for col, (number, meaning, count) in zip(st.columns(len(figures)), figures):
        with col.container(border=True, key=f"tile_{number}"):
            st.header(number, anchor=False)
            st.caption(meaning)
            if count:
                st.caption(count)


# A wider page and tinted panels, so the sections read as separate blocks.
PAGE_CSS = """
<style>
[data-testid="stMainBlockContainer"]{max-width:68rem}
[class*="st-key-panel"]{background:#1A202B}
[class*="st-key-panel"] [data-testid="stCaptionContainer"] p{text-wrap:balance}
[class*="st-key-tile"]{min-height:13.7rem}
[class*="st-key-tile"] [data-testid="stElementContainer"]:nth-child(2) [data-testid="stCaptionContainer"]{min-height:5.5rem}
</style>
"""


def problem() -> None:
    """Why the problem matters, then the pipeline at a glance."""
    st.html(PAGE_CSS)
    st.title("Can a robot's cameras screen a building for ADA compliance?")
    st.markdown(
        "A door a few inches too narrow, or a control mounted too high, can decide whether a person with a disability can use "
        "a building at all. Checking this still takes a person with a tape measure, so we test whether "
        "stereo cameras can flag problems automatically."
    )
    st.caption(f":material/info: {DISCLAIMER}")

    left, right = st.columns([3, 2])
    with left.container(border=True, height="stretch", key="panel_buildings"):
        st.markdown("**Buildings still fall short**")
        st.caption("Virginia state audit of 12 state-run health facilities, 2024")
        _cards(
            [
                ("67%", "of facilities lacked an accessible route or entrance from parking", "8 of 12"),
                ("32%", "of restrooms had door width, hardware or clearance out of range", "19 of 60"),
                ("43%", "of restrooms had items mounted out of reach", "25 of 58"),
            ]
        )
    with right.container(border=True, height="stretch", key="panel_people"):
        st.markdown("**Who it affects**")
        st.caption("US adults, CDC")
        _cards([("28.7%", "have a disability", ""), ("12.2%", "have a mobility disability", "")])
    st.caption(
        f"Sources: [Virginia Office of the State Inspector General, report 2024-PA-004]({VA_AUDIT}), [CDC]({CDC}), "
        f"[CDC by type]({CDC_TYPES}). The audit covers one state agency, not all US buildings."
    )

    with st.container(border=True, key="panel_pipeline"):
        st.markdown("**How it works**")
        st.markdown(" → ".join(f":red-badge[{step}]" for step in PIPELINE))
