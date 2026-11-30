"""Identity (recognition) check for generated objects, ported from abc-engine v3 (engine/geom/recognise.py).

No ML. A build is judged against hand-written identity rules for its word (identity.yaml, copied from v3): how many of each
named part it needs, how the parts sit relative to each other, proportion ratios, and silhouette ranges seen from the front,
side and top. ``check`` returns the failed rules; an empty list means the object still reads as that word. A generated
object that fails must not ship: the caller redraws, and if it still fails falls back to the stored picture (a counted repeat).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from ..g3d.mesh import Mesh

RULES_PATH = Path(__file__).with_name("identity.yaml")
IDENTITY_ASPECT = (0.2, 3.6)
PX = 128
DEFECT_DEPTH = 0.07
HOLE_MIN = 0.004
VIEWS = {"front": (0, 1), "side": (2, 1), "top": (0, 2)}
NamedParts = list[tuple[str, Mesh]]

# Rules for words v3 did not cover (v3 drew those from emoji). Same format as identity.yaml.
EXTRA_RULES: dict[str, dict] = {
    "giraffe": {"parts": {"leg": [4, 4], "head": [1, 1], "ear": [2, 2], "tail": [1, 1], "body": [1, 1], "neck": [1, 1], "horn": [2, 2], "trunk": [0, 0]},
                "relations": ["head above body", "neck above leg", "ear above head"], "ratios": [{"a": "neck.y", "b": "body.y", "range": [0.7, 3.0]}, {"a": "leg.y", "b": "body.y", "range": [0.8, 4.0]}],
                "views": {"side": {"aspect": [0.45, 1.5]}}},
    "goat": {"parts": {"leg": [4, 4], "head": [1, 1], "ear": [2, 2], "tail": [1, 1], "body": [1, 1], "horn": [2, 2], "trunk": [0, 0]}, "relations": ["head above body", "ear above head"],
             "ratios": [{"a": "leg.y", "b": "body.y", "range": [0.45, 2.0]}], "views": {"side": {"aspect": [0.9, 2.4]}}},
}


@lru_cache(maxsize=1)
def load_rules() -> dict:
    rules = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8")) or {}
    rules.update(EXTRA_RULES)
    return rules


def rules_for(word: str) -> dict | None:
    r = load_rules()
    key = word.lower().replace(" ", "").replace("-", "")
    block = r.get(key) or r.get(word.lower())
    for _ in range(4):
        if not isinstance(block, dict) or "same_as" not in block:
            break
        block = r.get(block["same_as"])
    return block if isinstance(block, dict) and "same_as" not in block and "emoji_iou" not in block else None


def has_rules(word: str) -> bool:
    return rules_for(word) is not None


# ── silhouettes ────────────────────────────────────────────────────────────────────────────────
def view_mask(pos: np.ndarray, idx: np.ndarray, h_axis: int, v_axis: int, px: int = PX):
    import cv2

    p = pos[:, [h_axis, v_axis]].astype(np.float64)
    lo, hi = p.min(0), p.max(0)
    ext = np.maximum(hi - lo, 1e-9)
    scale = (px - 2) / float(ext.max())
    q = (p - lo) * scale + 1.0
    q[:, 1] = (ext[1] * scale + 2.0) - q[:, 1]
    w, h = int(np.ceil(ext[0] * scale + 2)), int(np.ceil(ext[1] * scale + 2))
    img = np.zeros((h, w), np.uint8)
    a, b, c = q[idx[:, 0]], q[idx[:, 1]], q[idx[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    n = np.minimum(np.ceil(area * 1.6).astype(np.int64) + 3, 400)
    tri = np.repeat(np.arange(len(idx)), n)
    r = np.random.default_rng(0).random((len(tri), 2))
    flip = r.sum(1) > 1.0
    r[flip] = 1.0 - r[flip]
    pts = a[tri] + r[:, :1] * (b[tri] - a[tri]) + r[:, 1:] * (c[tri] - a[tri])
    xi, yi = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1), np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
    img[yi, xi] = 255
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return img > 0, float(ext[0]), float(ext[1])


def descriptors(mask: np.ndarray, ext_w: float, ext_h: float) -> dict:
    import cv2

    area = float(mask.sum())
    h, w = mask.shape
    out = {"aspect": ext_w / max(ext_h, 1e-9), "fill": area / max(h * w, 1)}
    cnts, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {**out, "solidity": 1.0, "extremities": 0, "holes": 0, "symmetry": 1.0, "mass_top": 0.33}
    big = max(range(len(cnts)), key=lambda i: cv2.contourArea(cnts[i]) if hier[0][i][3] < 0 else -1)
    hull = cv2.convexHull(cnts[big])
    out["solidity"] = area / max(float(cv2.contourArea(hull)), 1.0)
    n_ext = 0
    hi_idx = cv2.convexHull(cnts[big], returnPoints=False)
    if hi_idx is not None and len(hi_idx) > 3 and len(cnts[big]) > 3:
        try:
            d = cv2.convexityDefects(cnts[big], hi_idx)
        except cv2.error:
            d = None
        if d is not None:
            n_ext = int(sum(1 for x in d.reshape(-1, 4)[:, 3] / 256.0 if x >= DEFECT_DEPTH * max(h, w)))
    out["extremities"] = n_ext + 1
    out["holes"] = int(sum(1 for i in range(len(cnts)) if hier[0][i][3] >= 0 and cv2.contourArea(cnts[i]) >= HOLE_MIN * h * w))
    out["symmetry"] = float((mask & mask[:, ::-1]).sum() / max((mask | mask[:, ::-1]).sum(), 1))
    out["mass_top"] = float(mask[: max(h // 3, 1)].sum() / max(area, 1.0))
    return out


def view_descriptors(mesh: Mesh) -> dict[str, dict]:
    return {name: descriptors(*view_mask(mesh.pos, mesh.idx, a, b)) for name, (a, b) in VIEWS.items()}


# ── parts ───────────────────────────────────────────────────────────────────────────────────────
def part_stats(parts: NamedParts) -> dict[str, dict]:
    groups: dict[str, list[Mesh]] = {}
    for name, mesh in parts:
        if mesh.n_triangles:
            groups.setdefault(name, []).append(mesh)
    out = {}
    for name, meshes in groups.items():
        lo = np.min([m.pos.min(0) for m in meshes], axis=0)
        hi = np.max([m.pos.max(0) for m in meshes], axis=0)
        out[name] = {"count": len(meshes), "centre": (lo + hi) / 2, "size": hi - lo}
    return out


REL_AXIS = {"above": (1, 1), "below": (1, -1), "front": (2, 1), "behind": (2, -1)}


def _relation(stats: dict, rule: str) -> str | None:
    a, op, b = rule.split()
    if a not in stats or b not in stats:
        return f"relation '{rule}': part missing"
    A, B = stats[a], stats[b]
    if op in REL_AXIS:
        axis, sign = REL_AXIS[op]
        if sign * (A["centre"][axis] - B["centre"][axis]) <= 0:
            return f"'{rule}' violated"
    elif op in ("wider", "taller", "longer"):
        axis = {"wider": 0, "taller": 1, "longer": 2}[op]
        if A["size"][axis] <= B["size"][axis]:
            return f"'{rule}' violated"
    elif op == "narrower" and A["size"][0] >= B["size"][0]:
        return f"'{rule}' violated"
    return None


def check(word: str, mesh: Mesh, parts: NamedParts | None = None) -> list[str]:
    """Failed identity rules ([] = it still reads as ``word``). Without named parts only the silhouette rules and the aspect limit apply."""
    bad: list[str] = []
    size = mesh.size()
    aspect = float(max(size[0], size[2]) / max(size[1], 1e-9))
    if not IDENTITY_ASPECT[0] <= aspect <= IDENTITY_ASPECT[1]:
        bad.append(f"overall aspect {aspect:.2f} outside {IDENTITY_ASPECT}")
    rules = rules_for(word)
    if not rules:
        return bad
    if parts:
        stats = part_stats(parts)
        for name, (lo, hi) in (rules.get("parts") or {}).items():
            n = stats.get(name, {}).get("count", 0)
            if not lo <= n <= hi:
                bad.append(f"part '{name}' x{n} not in [{lo}, {hi}]")
        for spec in rules.get("ratios") or []:
            (pa, aa), (pb, ab) = spec["a"].split("."), spec["b"].split(".")
            if pa not in stats or pb not in stats:
                bad.append(f"ratio {spec['a']}/{spec['b']}: part missing")
                continue
            axes = {"x": 0, "y": 1, "z": 2}
            ratio = float(stats[pa]["size"][axes[aa]]) / max(float(stats[pb]["size"][axes[ab]]), 1e-9)
            lo, hi = spec["range"]
            if not lo <= ratio <= hi:
                bad.append(f"ratio {spec['a']}/{spec['b']}={ratio:.2f} not in [{lo}, {hi}]")
        for rel in rules.get("relations") or []:
            message = _relation(stats, rel)
            if message:
                bad.append(message)
    views = rules.get("views") or {}
    if views and not bad:
        try:
            found = view_descriptors(mesh)
        except ImportError:   # OpenCV not installed: the part and ratio rules still ran, the silhouette rules are skipped
            return bad
        for view, metrics in views.items():
            for metric, (lo, hi) in metrics.items():
                value = found[view][metric]
                if not lo <= value <= hi:
                    bad.append(f"{view}.{metric}={value:.2f} not in [{lo}, {hi}]")
    return bad
