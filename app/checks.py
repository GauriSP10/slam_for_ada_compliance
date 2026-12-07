"""Run the real ADA pipeline one feature at a time, yielding progress events for the UI."""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Iterator

from slam_for_ada.ada.rules import load_rules, rule_for
from slam_for_ada.config import load_config
from slam_for_ada.dataio.annotations import load_annotations
from slam_for_ada.eval.ground_truth import load_ground_truth
from slam_for_ada.eval.minimal_scorer import results_rows, score
from slam_for_ada.fusion import fuse_observations
from slam_for_ada.pipeline import VisionPipeline

METHOD_NAMES = {"plane_offset": "height above floor", "stereo_depth": "stereo", "homography": "homography"}


def label(feature_id: str) -> str:
    return feature_id.replace("_", " ").capitalize()


def limit_text(rule) -> str:
    if rule is None:
        return "No ADA limit for this item"
    if rule.min_in is not None and rule.max_in is not None:
        limit = f"{rule.min_in:g} to {rule.max_in:g} in"
    elif rule.min_in is not None:
        limit = f"at least {rule.min_in:g} in"
    else:
        limit = f"at most {rule.max_in:g} in"
    return f"Required: {limit}" + (f" ({rule.citation})" if rule.citation else "")


def combined_verdict(verdicts: list[str]) -> str:
    """One verdict per item. Methods that disagree, or are too close to a limit, give 'borderline'."""
    unique = set(verdicts)
    return unique.pop() if len(unique) == 1 else "borderline"


def run_checks(method: str = "sgbm") -> Iterator[dict]:
    """Yield a ``plan`` event, then ``start``/``done`` per step, then one ``summary``."""
    warnings.filterwarnings("ignore")
    cfg = load_config()
    rules = load_rules(cfg.path("rules"))
    truths = load_ground_truth(cfg.path("ground_truth"))
    groups = defaultdict(list)
    for ann in load_annotations(cfg.path("annotations"), cfg.path("bags")):
        groups[ann.feature_id].append(ann)
    order = sorted(groups, key=lambda f: (rule_for(f, rules) is None, f))

    steps = [{"id": "_setup", "title": "Load cameras and ADA rules"}, {"id": "_floor", "title": "Find the floor"}]
    steps += [{"id": f, "title": label(f)} for f in order]
    yield {"type": "plan", "steps": steps}

    yield {"type": "start", "id": "_setup"}
    pipe = VisionPipeline(cfg, method)
    depth_of, cache = pipe.stack.depth, {}

    def cached_depth(cam_set):  # several features share a frame: compute its depth once
        key = (cam_set.ref.bag, cam_set.ref.index)
        if key not in cache:
            cache[key] = depth_of(cam_set)
        return cache[key]

    pipe.stack.depth = cached_depth
    yield {"type": "done", "id": "_setup", "status": "info", "detail": f"{len(rules)} rules, {pipe.stack.method} stereo"}

    yield {"type": "start", "id": "_floor"}
    floor = pipe.pooled_floor()
    yield {"type": "done", "id": "_floor", "status": "info", "detail": f"Camera is {floor.d:.2f} m above the floor"}

    counts = {"pass": 0, "fail": 0, "borderline": 0, "no_rule": 0, "unmeasured": 0}
    attention: list[str] = []
    everything = []
    for feature in order:
        yield {"type": "start", "id": feature}
        rule = rule_for(feature, rules)
        measurements, _ = pipe.run(groups[feature])
        results = score(fuse_observations(measurements), truths, rules) if measurements else []
        if not results:
            counts["unmeasured"] += 1
            note = "Could not be measured reliably"
            yield {"type": "done", "id": feature, "status": "unmeasured", "detail": note, "limit": limit_text(rule)}
            continue
        everything += results
        status = combined_verdict([r.measured_verdict.value for r in results])
        counts[status] += 1
        if status in ("fail", "borderline"):
            attention.append(f"{label(feature)}: {'does not comply' if status == 'fail' else 'check by hand'}")
        values = "; ".join(
            f"{r.estimate.value_in:.1f} ± {r.estimate.sigma_in:.1f} in ({METHOD_NAMES.get(r.estimate.method.value, '')})" for r in results
        )
        yield {
            "type": "done",
            "id": feature,
            "status": status,
            "detail": f"Measured {values}",
            "limit": limit_text(rule),
            "tape": f"Tape measure: {results[0].truth.value_in:g} in",
        }

    yield {
        "type": "summary",
        "counts": counts,
        "attention": attention,
        "rows": results_rows(everything),
        "checked": len(order),
        "not_checked": max(0, len(truths) - len(order)),
    }
