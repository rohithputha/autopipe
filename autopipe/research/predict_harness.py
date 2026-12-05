"""Run a candidate's predict() over a list of inputs. Standalone on purpose (stdlib only): it runs with the
candidate's own interpreter / virtualenv, possibly with packages that conflict with the platform's.

    python predict_harness.py <candidate_dir> <requests.json> <predictions.jsonl>

requests.json: [{"item_id": str, "media": str, "inputs": {...}}, ...]
Each output line: {"item_id", "pred" | "error", "wall_s"}.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path


def main(candidate_dir: str, requests_path: str, out_path: str) -> int:
    cand = Path(candidate_dir).resolve()
    sys.path.insert(0, str(cand))
    t0 = time.perf_counter()
    try:
        spec = importlib.util.spec_from_file_location("candidate_predict", cand / "predict.py")
        assert spec and spec.loader, "predict.py not found"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        predict = mod.predict
    except Exception:
        Path(out_path).write_text(json.dumps({"item_id": "__import__", "error": traceback.format_exc()[-3000:],
                                              "wall_s": time.perf_counter() - t0}) + "\n")
        return 1
    import_s = time.perf_counter() - t0
    reqs = json.loads(Path(requests_path).read_text())
    with open(out_path, "w") as fh:
        fh.write(json.dumps({"item_id": "__import__", "wall_s": import_s}) + "\n")
        for r in reqs:
            t = time.perf_counter()
            try:
                pred = predict(r["media"], r.get("inputs") or {})
                rec = {"item_id": r["item_id"], "pred": pred}
            except Exception as e:
                rec = {"item_id": r["item_id"], "error": f"{type(e).__name__}: {e}",
                       "traceback": traceback.format_exc()[-2000:]}
            rec["wall_s"] = time.perf_counter() - t
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
