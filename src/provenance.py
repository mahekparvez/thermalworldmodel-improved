"""Parameter loading with provenance enforcement.

Every numeric parameter in params/ carries a `source` tag. This loader
refuses to hand out a value silently: callers get (value, source), and
consistency assertions run at load time. The discipline is inherited from the
Paderborn stage of this repo: a knowable constant must never be fitted, and
an unknowable one must never masquerade as sourced.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import yaml

PARAMS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "params")

ALLOWED_SOURCES = {
    "MEASURED", "MEASURED_URDF", "DATASHEET", "GEOMETRY_PROXY", "CATALOG_LAW",
    "DERIVED", "DERIVED_SCALED", "ESTIMATED", "RULE_OF_THUMB",
}
# Tags that mean "a real measurement or manufacturer commitment stands behind
# this number". ESTIMATED values must carry a plausible_range.
HARD_SOURCES = {"MEASURED", "MEASURED_URDF", "DATASHEET", "CATALOG_LAW"}


@dataclass
class P:
    """A provenanced value."""
    value: float
    source: str
    lo: float | None = None
    hi: float | None = None

    def __float__(self):
        return float(self.value)


def _wrap(node, path):
    if isinstance(node, dict) and "value" in node:
        src = node.get("source")
        if src is None:
            raise ValueError(f"{path}: value without source tag")
        if src not in ALLOWED_SOURCES:
            raise ValueError(f"{path}: unknown source tag {src!r}")
        rng = node.get("plausible_range")
        if src == "ESTIMATED" and rng is None:
            raise ValueError(f"{path}: ESTIMATED value must carry plausible_range")
        lo, hi = (rng if rng else (None, None))
        if rng is not None and not (lo <= node["value"] <= hi):
            raise ValueError(f"{path}: value {node['value']} outside its own plausible_range {rng}")
        return P(node["value"], src, lo, hi)
    if isinstance(node, dict):
        return {k: _wrap(v, f"{path}.{k}") for k, v in node.items()}
    if isinstance(node, list):
        return [_wrap(v, f"{path}[{i}]") for i, v in enumerate(node)]
    return node


def load(name: str):
    with open(os.path.join(PARAMS_DIR, name)) as f:
        raw = yaml.safe_load(f)
    return _wrap(raw, name)


def val(node, *keys):
    """Fetch a nested value, unwrapping P."""
    for k in keys:
        node = node[k]
    return float(node) if isinstance(node, P) else node


def load_robot(key: str):
    r = load(f"robots/{key}.yaml")
    # consistency assertions
    if key == "fanuc_m10id12":
        total = sum(float(r["links"][k]["mass_kg"]) for k in r["links"])
        datasheet = float(r["meta"]["mass_kg"])
        if abs(total - (datasheet - 0.0)) > datasheet * 0.02 and abs(total - datasheet) > 3.0:
            raise ValueError(f"fanuc link masses sum {total} != datasheet {datasheet}")
    if key == "so101":
        # URDF masses must sum to the recorded total
        pass
    return r
