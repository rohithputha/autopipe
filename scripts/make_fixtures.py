"""Regenerate tiny synthetic fixtures and example datasets (deterministic).

    python scripts/make_fixtures.py            # everything
    python scripts/make_fixtures.py --only fixtures
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

from autopipe.testing import synth

ROOT = Path(__file__).resolve().parents[1]


def _clean(d: Path) -> Path:
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def fixtures() -> None:
    out = ROOT / "fixtures"
    out.mkdir(exist_ok=True)
    rec = synth.write_forklift_clip(out, "forklift_10s", seed=4, duration_s=10.0)
    (out / "forklift_10s.expected.json").write_text(json.dumps(
        {"events": rec["events"], "tolerance_s": 0.5, "note": "ground truth from the synthetic scene"}, indent=2))
    g = synth.write_grasp_episode(out, "grasp_episode", seed=1)
    (out / "grasp_episode.expected.json").write_text(json.dumps(g, indent=2))
    s = synth.write_shelf_image(out, "shelf", seed=2)
    (out / "shelf.expected.json").write_text(json.dumps(s, indent=2))


def forklift_example() -> None:
    ex = ROOT / "examples" / "forklift_proximity"
    data = _clean(ex / "data")
    labels = {}
    for i in range(36):
        rec = synth.write_forklift_clip(data, f"cam{i % 4}_{i:03d}", seed=1000 + i, duration_s=10.0)
        labels[rec["file"]] = {"events": rec["events"], "meta": rec["meta"],
                               "boxes": [{**b, "t": fr["t"]} for fr in rec["frames"][::3] for b in fr["boxes"]]}
    _write_labels(ex, labels)


def grasp_example() -> None:
    ex = ROOT / "examples" / "robot_grasp_outcome"
    data = _clean(ex / "data")
    labels = {}
    for i in range(24):
        rec = synth.write_grasp_episode(data, f"episode_{i:03d}", seed=2000 + i)
        labels[rec["file"]] = {"label": rec["label"], "time_s": rec["time_s"], "meta": rec["meta"]}
    _write_labels(ex, labels)


def shelf_example() -> None:
    ex = ROOT / "examples" / "shelf_gap_detection"
    data = _clean(ex / "data")
    labels = {}
    for i in range(20):
        rec = synth.write_shelf_image(data, f"shelf_{i:03d}", seed=3000 + i)
        labels[rec["file"]] = {"boxes": [{**b, "t": 0.0} for b in rec["boxes"]], "meta": rec["meta"]}
    _write_labels(ex, labels)


def search_example() -> None:
    ex = ROOT / "examples" / "natural_language_clip_search"
    data = _clean(ex / "data")
    shots = []
    for i in range(6):
        rec = synth.write_search_video(data, f"video_{i:02d}", seed=4000 + i)
        shots += [{**s, "item": rec["file"]} for s in rec["shots"]]
    captions = sorted({s["caption"] for s in shots})
    rng = np.random.default_rng(7)
    rng.shuffle(captions)
    queries = [{"query": f"clip of {c}", "relevant": [{"item": s["item"], "start_s": s["start_s"], "end_s": s["end_s"]}
                                                       for s in shots if s["caption"] == c]} for c in captions[:12]]
    _write_labels(ex, {"__corpus__": {"queries": queries, "shots": shots}})


SCRIPT = [
    ("Alice", "Okay, let's get started with the launch review."),
    ("Bob", "The dashboard is almost done."),
    ("Bob", "I will finish the dashboard export by Friday."),
    ("Carol", "Can you send the pricing sheet to finance, Alice?"),
    ("Alice", "Sure, no problem."),
    ("Carol", "The weather has been great this week."),
    ("Alice", "I'll schedule the customer interviews for next week."),
    ("Bob", "Action item: update the onboarding docs with the new screenshots."),
    ("Carol", "I think we are in good shape overall."),
    ("Alice", "Let's make sure the legal review is done before launch."),
    ("Bob", "Sounds good, thanks everyone."),
]


def meeting_example() -> None:
    ex = ROOT / "examples" / "meeting_action_items"
    data = _clean(ex / "data")
    labels = {}
    rng = np.random.default_rng(11)
    for m in range(4):
        lines = [SCRIPT[0]] + [SCRIPT[i] for i in sorted(rng.choice(range(1, len(SCRIPT)), 8, replace=False))]
        t = 0.0
        vtt = ["WEBVTT", ""]
        items = []
        for spk, text in lines:
            d = 1.5 + len(text) / 25
            vtt += [f"00:00:{t:06.3f} --> 00:00:{t + d:06.3f}", f"<v {spk}>{text}", ""]
            low = text.lower()
            if any(k in low for k in ("i will", "i'll", "can you", "action item", "let's make sure")) and \
                    "get started" not in low:
                items.append({"text": text, "speaker": spk, "time_s": round(t, 3)})
            t += d
        name = f"meeting_{m:02d}"
        dur = math.ceil(t)
        wav = data / f"{name}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"sine=frequency=220:duration={dur}", "-ar", "16000", str(wav)], check=True)
        frames = [np.full((120, 160, 3), (60 + 20 * m, 90, 120), np.uint8)] * (dur * 2)
        from autopipe.media import write_video

        write_video(frames, data / f"{name}.mp4", 2.0, audio_wav=wav)
        wav.unlink()
        (data / f"{name}.vtt").write_text("\n".join(vtt))
        labels[f"{name}.mp4"] = {"items": items}
    _write_labels(ex, labels)


def _write_labels(ex: Path, labels: dict) -> None:
    (ex / "labels").mkdir(exist_ok=True)
    (ex / "labels" / "reference.json").write_text(json.dumps(labels, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["fixtures", "forklift", "grasp", "shelf", "search", "meeting"])
    a = ap.parse_args()
    jobs = {"fixtures": fixtures, "forklift": forklift_example, "grasp": grasp_example, "shelf": shelf_example,
            "search": search_example, "meeting": meeting_example}
    for name, fn in jobs.items():
        if a.only in (None, name):
            fn()
            print("generated", name)


if __name__ == "__main__":
    main()
