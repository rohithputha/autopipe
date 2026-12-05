"""A tiny, safe expression language over per-timestamp scene state.

Example: ``distance(person, forklift) < 2.0 and present(person)``.
Bare names are class labels. Only whitelisted functions/operators are allowed.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from autopipe.pipelines.types import Detection

INF = float("inf")
NAN = float("nan")


@dataclass
class SceneObject:
    label: str
    det: Detection
    ground: tuple[float, float] | None = None  # metres on the ground plane, if a homography is known


@dataclass
class SceneState:
    t: float
    objects: list[SceneObject]
    width: int
    height: int
    history: dict[str, float] | None = None  # label -> max normalised centre-y seen so far (for rise())

    def of(self, label: str) -> list[SceneObject]:
        return [o for o in self.objects if o.label == label]


def foot(d: Detection) -> tuple[float, float]:
    return (d.x1 + d.x2) / 2, d.y2


def to_ground(Hm: np.ndarray, pt: tuple[float, float]) -> tuple[float, float]:
    v = Hm @ np.array([pt[0], pt[1], 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def _fns(s: SceneState) -> dict[str, Callable[..., Any]]:
    W, H = max(1, s.width), max(1, s.height)

    def distance(a: str, b: str) -> float:
        best = INF
        for oa in s.of(a):
            for ob in s.of(b):
                if oa.ground is not None and ob.ground is not None:
                    d = math.dist(oa.ground, ob.ground)
                else:
                    d = math.dist(foot(oa.det), foot(ob.det))
                best = min(best, d)
        return best

    def pixel_distance(a: str, b: str) -> float:
        best = INF
        for oa in s.of(a):
            for ob in s.of(b):
                best = min(best, math.dist(foot(oa.det), foot(ob.det)) / W)
        return best

    def near(a: str, b: str, k: float = 1.0) -> bool:
        """Image-space proximity: foot points closer than k x (height of the `a` box)."""
        for oa in s.of(a):
            ha = oa.det.y2 - oa.det.y1
            for ob in s.of(b):
                if math.dist(foot(oa.det), foot(ob.det)) < k * ha:
                    return True
        return False

    def present(a: str) -> bool:
        return bool(s.of(a))

    def count(a: str) -> int:
        return len(s.of(a))

    def y(a: str) -> float:
        objs = s.of(a)
        return min(((o.det.y1 + o.det.y2) / 2 / H for o in objs), default=NAN)

    def x(a: str) -> float:
        objs = s.of(a)
        return min(((o.det.x1 + o.det.x2) / 2 / W for o in objs), default=NAN)

    def rise(a: str) -> float:
        """How far (fraction of frame height) class `a` is above the lowest position it has had so far."""
        cur = y(a)
        lowest = (s.history or {}).get(a)
        if lowest is None or cur != cur:  # nan
            return 0.0
        return lowest - cur

    def height(a: str) -> float:
        return max(((o.det.y2 - o.det.y1) / H for o in s.of(a)), default=0.0)

    def width(a: str) -> float:
        return max(((o.det.x2 - o.det.x1) / W for o in s.of(a)), default=0.0)

    def overlap(a: str, b: str) -> bool:
        from autopipe.blocks.backends.detectors import iou

        return any(iou(oa.det, ob.det) > 0 for oa in s.of(a) for ob in s.of(b))

    return {"distance": distance, "pixel_distance": pixel_distance, "near": near, "present": present,
            "count": count, "y": y, "x": x, "rise": rise, "height": height, "width": width, "overlap": overlap,
            "abs": abs, "min": min, "max": max}


FUNCTION_NAMES = {"distance", "pixel_distance", "near", "present", "count", "y", "x", "rise", "height", "width",
                  "overlap",
                  "abs", "min", "max"}

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq,
        ast.NotEq: operator.ne}


class RuleError(ValueError):
    pass


def compile_rule(expr: str) -> ast.Expression:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise RuleError(f"invalid rule {expr!r}: {e}") from None
    for node in ast.walk(tree):
        ok = isinstance(node, (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub,
                               ast.Compare, ast.Call, ast.Name, ast.Constant, ast.BinOp, ast.Load, *_BIN, *_CMP))
        if not ok:
            raise RuleError(f"rule {expr!r}: construct {type(node).__name__} is not allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTION_NAMES:
                raise RuleError(f"rule {expr!r}: only functions {sorted(FUNCTION_NAMES)} are allowed")
            if node.keywords:
                raise RuleError("keyword arguments are not allowed in rules")
    return tree


def evaluate(tree: ast.Expression, state: SceneState) -> Any:
    fns = _fns(state)

    def ev(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.BoolOp):
            vals = [bool(ev(v)) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            return (not v) if isinstance(n.op, ast.Not) else -v
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, comp in zip(n.ops, n.comparators, strict=True):
                right = ev(comp)
                if not _CMP[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.BinOp):
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.Call):
            assert isinstance(n.func, ast.Name)
            return fns[n.func.id](*[ev(a) for a in n.args])
        if isinstance(n, ast.Name):
            return n.id  # class label
        if isinstance(n, ast.Constant):
            return n.value
        raise RuleError(f"unsupported node {type(n).__name__}")

    return ev(tree)
