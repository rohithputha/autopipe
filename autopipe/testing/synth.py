"""Procedural scene generators used for fixtures, example datasets and CI.

These produce *synthetic* videos/images with exact ground truth so that the
whole platform (blocks, metrics, agents, fine-tuning) can be exercised offline
without customer data or model downloads. They are test tooling, not product
features. Every generator is deterministic given its seed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from autopipe.media import write_video

# --------------------------------------------------------------------------
# Forklift / person warehouse scene
# --------------------------------------------------------------------------

W, H = 640, 360
WORLD_X, WORLD_Y = 20.0, 15.0
# image <-> ground-plane correspondences (meters). Shared with the homography block via calib sidecar.
IMG_PTS = np.array([[40, 350], [600, 350], [470, 120], [170, 120]], np.float32)
WORLD_PTS = np.array([[0, 0], [WORLD_X, 0], [WORLD_X, WORLD_Y], [0, WORLD_Y]], np.float32)
H_W2I = cv2.getPerspectiveTransform(WORLD_PTS, IMG_PTS)

PERSON_BGR = (185, 95, 35)  # blue coveralls
SKIN_BGR = (120, 160, 215)
FORKLIFT_BGR = (20, 195, 245)  # yellow
MAST_BGR = (55, 55, 55)
BARRIER_BGR = (10, 110, 250)  # orange
SHELF_BGR = (40, 70, 110)


def w2i(x: float, y: float) -> tuple[float, float]:
    p = H_W2I @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def px_per_m(x: float, y: float) -> float:
    a = w2i(x - 0.5, y)
    b = w2i(x + 0.5, y)
    return math.hypot(b[0] - a[0], b[1] - a[1])


@dataclass
class Path2D:
    """Piecewise-linear trajectory: list of (t, x, y) knots."""

    knots: list[tuple[float, float, float]]

    def at(self, t: float) -> tuple[float, float]:
        ks = self.knots
        if t <= ks[0][0]:
            return ks[0][1], ks[0][2]
        for (t0, x0, y0), (t1, x1, y1) in zip(ks, ks[1:], strict=False):
            if t0 <= t <= t1:
                a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                return x0 + a * (x1 - x0), y0 + a * (y1 - y0)
        return ks[-1][1], ks[-1][2]


@dataclass
class Entity:
    kind: str  # person | forklift | barrier
    path: Path2D
    eid: int


@dataclass
class ForkliftScene:
    seed: int
    duration_s: float
    fps: float
    brightness: float
    entities: list[Entity]
    meta: dict[str, Any] = field(default_factory=dict)


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def make_forklift_scene(seed: int, duration_s: float = 12.0, fps: float = 15.0) -> ForkliftScene:
    rng = np.random.default_rng(seed)
    D = duration_s
    ents: list[Entity] = []
    # forklift drives across the floor
    yf0, yf1 = rng.uniform(3, 11), rng.uniform(3, 11)
    left_to_right = rng.random() < 0.5
    xa, xb = (1.5, 18.5) if left_to_right else (18.5, 1.5)
    pause = rng.random() < 0.3
    if pause:
        tm = D * rng.uniform(0.4, 0.6)
        xm = (xa + xb) / 2
        fk = Path2D([(0, xa, yf0), (tm - 1, xm, (yf0 + yf1) / 2), (tm + 1, xm, (yf0 + yf1) / 2), (D, xb, yf1)])
    else:
        fk = Path2D([(0, xa, yf0), (D, xb, yf1)])
    ents.append(Entity("forklift", fk, 0))

    scenario = rng.choice(["approach", "near_miss", "far"], p=[0.5, 0.25, 0.25])
    n_people = 1 + int(rng.random() < 0.35)
    for pid in range(n_people):
        sx, sy = rng.uniform(1, 19), rng.uniform(1, 13)
        ex, ey = rng.uniform(1, 19), rng.uniform(1, 13)
        if pid == 0 and scenario in ("approach", "near_miss"):
            tm = D * rng.uniform(0.3, 0.7)
            fx, fy = fk.at(tm)
            r = rng.uniform(1.2, 1.85) if scenario == "approach" else rng.uniform(2.7, 3.6)
            for _ in range(50):  # people stand next to, not inside, the forklift footprint
                ang = rng.uniform(0, 2 * math.pi)
                dx, dy = r * math.cos(ang), r * math.sin(ang)
                if abs(dx) > 1.3 or abs(dy) > 0.9:
                    break
            mx, my = _clip(fx + dx, 0.3, 19.7), _clip(fy + dy, 0.3, 14.7)
            linger = rng.uniform(0.5, 2.0)
            knots = [(0.0, sx, sy), (tm - linger / 2, mx, my), (tm + linger / 2, mx, my), (D, ex, ey)]
            # keep walking speed plausible: start/end near the meeting point
            knots[0] = (0.0, _clip(mx + rng.uniform(-4, 4), 0.3, 19.7), _clip(my + rng.uniform(-3, 3), 0.3, 14.7))
            knots[-1] = (D, _clip(mx + rng.uniform(-4, 4), 0.3, 19.7), _clip(my + rng.uniform(-3, 3), 0.3, 14.7))
            path = Path2D(knots)
        else:
            path = Path2D([(0.0, sx, sy), (D, ex, ey)])
        ents.append(Entity("person", path, 1 + pid))
    if rng.random() < 0.5:
        bx, by = rng.uniform(2, 18), rng.uniform(2, 12)
        ents.append(Entity("barrier", Path2D([(0, bx, by)]), 9))
    brightness = float(rng.choice([rng.uniform(0.55, 0.75), rng.uniform(0.9, 1.15)]))
    return ForkliftScene(seed, D, fps, brightness, ents, {"scenario": str(scenario), "n_people": n_people})


def _background(brightness: float) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (128, 128, 128)
    img[:120] = (150, 140, 130)  # back wall
    # floor grid lines in world coords
    for x in np.arange(0, WORLD_X + 0.1, 2.5):
        a, b = w2i(x, 0), w2i(x, WORLD_Y)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (115, 115, 115), 1)
    for y in np.arange(0, WORLD_Y + 0.1, 2.5):
        a, b = w2i(0, y), w2i(WORLD_X, y)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (115, 115, 115), 1)
    # shelves on the back wall
    for i in range(6):
        x0 = 30 + i * 100
        cv2.rectangle(img, (x0, 40), (x0 + 80, 118), SHELF_BGR, -1)
        for k in range(3):
            cv2.line(img, (x0, 60 + k * 20), (x0 + 80, 60 + k * 20), (30, 50, 80), 2)
    return img


def entity_box(kind: str, x: float, y: float) -> tuple[float, float, float, float]:
    fx, fy = w2i(x, y)
    s = px_per_m(x, y)
    if kind == "person":
        return fx - 0.3 * s, fy - 1.75 * s, fx + 0.3 * s, fy
    if kind == "forklift":
        return fx - 1.1 * s, fy - 2.4 * s, fx + 1.1 * s, fy
    return fx - 0.75 * s, fy - 0.5 * s, fx + 0.75 * s, fy  # barrier


def _draw_entity(img: np.ndarray, kind: str, x: float, y: float) -> None:
    fx, fy = w2i(x, y)
    s = px_per_m(x, y)
    if kind == "person":
        cv2.rectangle(img, (int(fx - 0.3 * s), int(fy - 1.5 * s)), (int(fx + 0.3 * s), int(fy)), PERSON_BGR, -1)
        cv2.circle(img, (int(fx), int(fy - 1.62 * s)), max(2, int(0.13 * s)), SKIN_BGR, -1)
    elif kind == "forklift":
        cv2.rectangle(img, (int(fx - 1.1 * s), int(fy - 1.3 * s)), (int(fx + 0.8 * s), int(fy - 0.2 * s)),
                      FORKLIFT_BGR, -1)
        cv2.rectangle(img, (int(fx + 0.8 * s), int(fy - 2.4 * s)), (int(fx + 1.1 * s), int(fy)), MAST_BGR, -1)
        cv2.rectangle(img, (int(fx - 0.9 * s), int(fy - 2.0 * s)), (int(fx + 0.3 * s), int(fy - 1.9 * s)),
                      MAST_BGR, -1)
        for wx in (-0.7, 0.4):
            cv2.circle(img, (int(fx + wx * s), int(fy - 0.2 * s)), max(2, int(0.22 * s)), (20, 20, 20), -1)
    else:
        cv2.rectangle(img, (int(fx - 0.75 * s), int(fy - 0.5 * s)), (int(fx + 0.75 * s), int(fy)), BARRIER_BGR, -1)


def render_forklift_scene(scene: ForkliftScene) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Return frames and per-frame ground truth: {t, boxes:[{label,x1..y2,id}], min_dist}."""
    rng = np.random.default_rng(scene.seed + 7)
    bg = _background(1.0)
    n = int(round(scene.duration_s * scene.fps))
    frames, gt = [], []
    for i in range(n):
        t = i / scene.fps
        img = bg.copy()
        placed = []
        for e in scene.entities:
            x, y = e.path.at(t)
            placed.append((y, e, x))
        for y, e, x in sorted(placed, key=lambda p: -p[0]):  # far (large y) first
            _draw_entity(img, e.kind, x, y)
        img = np.clip(img.astype(np.float32) * scene.brightness + rng.normal(0, 2.0, img.shape), 0, 255)
        frames.append(img.astype(np.uint8))
        boxes: list[dict[str, Any]] = []
        for y, e, x in placed:
            x1, y1, x2, y2 = entity_box(e.kind, x, y)
            if e.kind == "barrier":
                continue
            boxes.append({"label": e.kind, "id": e.eid, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                          "world": [x, y]})
        dists = [
            math.dist(a["world"], b["world"])
            for a in boxes if a["label"] == "person"
            for b in boxes if b["label"] == "forklift"
        ]
        gt.append({"t": t, "boxes": boxes, "min_dist": min(dists) if dists else None})
    return frames, gt


def events_from_mask(ts: list[float], mask: list[bool], label: str, dt: float,
                     gap_s: float = 0.5, min_len_s: float = 0.3) -> list[dict[str, Any]]:
    events: list[list[float]] = []
    for t, m in zip(ts, mask, strict=True):
        if not m:
            continue
        if events and t - events[-1][1] <= gap_s + 1e-9:
            events[-1][1] = t
        else:
            events.append([t, t])
    out = []
    for s, e in events:
        e = e + dt
        if e - s >= min_len_s:
            out.append({"start_s": round(s, 3), "end_s": round(e, 3), "label": label, "confidence": 1.0})
    return out


def calib_sidecar() -> dict[str, Any]:
    return {"image_points": IMG_PTS.tolist(), "world_points": WORLD_PTS.tolist(), "units": "m"}


def write_forklift_clip(out_dir: Path, name: str, seed: int, duration_s: float = 12.0, fps: float = 15.0,
                        threshold_m: float = 2.0) -> dict[str, Any]:
    scene = make_forklift_scene(seed, duration_s, fps)
    frames, gt = render_forklift_scene(scene)
    video = out_dir / f"{name}.mp4"
    write_video(frames, video, fps)
    (out_dir / f"{name}.calib.json").write_text(json.dumps(calib_sidecar()))
    ts = [g["t"] for g in gt]
    mask = [g["min_dist"] is not None and g["min_dist"] < threshold_m for g in gt]
    events = events_from_mask(ts, mask, "forklift_person_proximity", 1 / fps)
    return {
        "file": video.name,
        "events": events,
        "frames": gt,
        "meta": {**scene.meta, "brightness": round(scene.brightness, 2), "seed": seed,
                 "lighting": "dim" if scene.brightness < 0.8 else "bright"},
    }


# --------------------------------------------------------------------------
# Robot grasp episodes (side view)
# --------------------------------------------------------------------------

OBJ_BGR = (40, 40, 220)  # red ball
GRIPPER_BGR = (90, 90, 90)
TABLE_Y = 290


def write_grasp_episode(out_dir: Path, name: str, seed: int, fps: float = 10.0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    D = 8.0
    outcome = rng.choice(["success", "slip", "miss"], p=[0.5, 0.3, 0.2])
    ox = rng.uniform(200, 440)
    t_down, t_close, t_lift = 1.5, 3.0, 3.5
    t_slip = float(rng.uniform(4.6, 6.5)) if outcome == "slip" else None
    n = int(D * fps)
    frames = []
    obj_r = 18
    top_y, low_y = 60.0, TABLE_Y - 2 * obj_r - 10
    fall_v = 0.0
    obj_y: float = TABLE_Y - obj_r
    gx_off = rng.uniform(25, 40) if outcome == "miss" else 0.0
    noise_rng = np.random.default_rng(seed + 1)
    for i in range(n):
        t = i / fps
        if t < t_down:
            gy = top_y
        elif t < t_close:
            gy = top_y + (low_y - top_y) * (t - t_down) / (t_close - t_down)
        elif t < t_lift:
            gy = low_y
        else:
            gy = max(top_y, low_y - (t - t_lift) * 90)
        attached = outcome == "success" or (outcome == "slip" and t_slip is not None and t < t_slip)
        if t >= t_lift and attached:
            obj_y = gy + 2 * obj_r + 6
            fall_v = 0.0
        elif obj_y < TABLE_Y - obj_r:
            fall_v += 600 / fps
            obj_y = min(TABLE_Y - obj_r, obj_y + fall_v / fps)
        img = np.full((360, 640, 3), (200, 205, 210), np.uint8)
        cv2.rectangle(img, (0, TABLE_Y), (640, 360), (60, 100, 140), -1)
        gx = ox + gx_off
        cv2.rectangle(img, (int(gx - 4), 0), (int(gx + 4), int(gy)), GRIPPER_BGR, -1)
        cv2.rectangle(img, (int(gx - 30), int(gy)), (int(gx + 30), int(gy + 10)), GRIPPER_BGR, -1)
        closed = t >= t_close
        fw = 22 if closed else 34
        for sgn in (-1, 1):
            cv2.rectangle(img, (int(gx + sgn * fw - 4), int(gy + 10)), (int(gx + sgn * fw + 4), int(gy + 2 * obj_r + 8)),
                          GRIPPER_BGR, -1)
        cv2.circle(img, (int(ox), int(obj_y)), obj_r, OBJ_BGR, -1)
        img = np.clip(img.astype(np.float32) + noise_rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        frames.append(img)
    write_video(frames, out_dir / f"{name}.mp4", fps)
    fail_time = None if outcome == "success" else (t_slip if outcome == "slip" else t_lift)
    return {"file": f"{name}.mp4", "label": "success" if outcome == "success" else "failure",
            "time_s": fail_time, "meta": {"outcome": str(outcome), "seed": seed}}


# --------------------------------------------------------------------------
# Shelf gap images
# --------------------------------------------------------------------------

PRODUCT_COLORS = [(40, 40, 200), (40, 160, 40), (200, 120, 40), (40, 200, 220), (160, 60, 160), (220, 220, 220)]


def write_shelf_image(out_dir: Path, name: str, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    img = np.full((360, 640, 3), (60, 60, 60), np.uint8)  # dark back panel
    rows = 3
    row_h = 100
    boxes = []
    for r in range(rows):
        y_shelf = 30 + (r + 1) * row_h + r * 10
        cv2.rectangle(img, (0, y_shelf), (640, y_shelf + 10), (150, 190, 210), -1)  # shelf edge
        n_fac = int(rng.integers(7, 11))
        fw = 600 / n_fac
        for f in range(n_fac):
            x0 = 20 + f * fw
            if rng.random() < 0.18:
                boxes.append({"label": "empty_facing", "x1": x0 + 2, "y1": y_shelf - 80, "x2": x0 + fw - 2,
                              "y2": y_shelf})
                continue
            color = PRODUCT_COLORS[int(rng.integers(len(PRODUCT_COLORS)))]
            ph = int(rng.integers(55, 80))
            cv2.rectangle(img, (int(x0 + 3), y_shelf - ph), (int(x0 + fw - 3), y_shelf), color, -1)
            cv2.rectangle(img, (int(x0 + 8), y_shelf - ph + 10), (int(x0 + fw - 8), y_shelf - ph + 22),
                          (250, 250, 250), -1)
    bright = rng.uniform(0.7, 1.1)
    img = np.clip(img.astype(np.float32) * bright + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"file": f"{name}.jpg", "boxes": boxes, "meta": {"seed": seed}}


# --------------------------------------------------------------------------
# Clip search videos: sequences of short "shots" with a moving coloured shape
# --------------------------------------------------------------------------

SHOT_COLORS = {"red": (40, 40, 220), "green": (40, 180, 40), "blue": (210, 90, 30), "yellow": (30, 210, 230)}
SHOT_SHAPES = ["ball", "box"]
SHOT_MOTIONS = ["left", "right", "up", "down"]


def write_search_video(out_dir: Path, name: str, seed: int, n_shots: int = 6, shot_s: float = 2.0,
                       fps: float = 10.0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    frames = []
    shots = []
    for k in range(n_shots):
        color = list(SHOT_COLORS)[int(rng.integers(4))]
        shape = SHOT_SHAPES[int(rng.integers(2))]
        motion = SHOT_MOTIONS[int(rng.integers(4))]
        bgc = tuple(int(v) for v in rng.integers(90, 140, 3))
        n = int(shot_s * fps)
        for i in range(n):
            a = i / max(1, n - 1)
            img = np.full((240, 320, 3), bgc, np.uint8)
            cx: float = 160
            cy: float = 120
            d = (a - 0.5) * 200
            if motion == "left":
                cx -= d
            elif motion == "right":
                cx += d
            elif motion == "up":
                cy -= d * 0.6
            else:
                cy += d * 0.6
            if shape == "ball":
                cv2.circle(img, (int(cx), int(cy)), 22, SHOT_COLORS[color], -1)
            else:
                cv2.rectangle(img, (int(cx - 22), int(cy - 22)), (int(cx + 22), int(cy + 22)), SHOT_COLORS[color], -1)
            frames.append(img)
        shots.append({"start_s": k * shot_s, "end_s": (k + 1) * shot_s,
                      "caption": f"a {color} {shape} moving {motion}"})
    write_video(frames, out_dir / f"{name}.mp4", fps)
    return {"file": f"{name}.mp4", "shots": shots}
