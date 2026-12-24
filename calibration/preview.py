"""Embed a single clip in a portable offline viewer."""
import json
from pathlib import Path

from .sparse_human_calibration import H_PRIME_PARENTS


def render(result, source, mode):
    names = result["body_names"]
    parents = [names.index(H_PRIME_PARENTS[k]) if H_PRIME_PARENTS[k] else -1 for k in names]
    frames = [*source, result["global_translation"], result["global_rotation"]]
    data = dict(names=names, parents=parents, fps=result["fps"], mode=mode,
                labels=[result["source_type"].upper(), result["robot_type"] + " H′"],
                frames=[a.astype(float).round(6).tolist() for a in frames])
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return Path(__file__).with_name("viewer.html").read_text(encoding="utf-8").replace("__DATA__", payload)
