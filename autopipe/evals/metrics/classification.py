"""Classification metrics: accuracy, per-class P/R/F1, macro F1, mean time error."""

from __future__ import annotations


def classification_metrics(pred: list[str | None], gt: list[str | None], pred_times: list[float | None] | None = None,
                           gt_times: list[float | None] | None = None) -> dict[str, float]:
    if len(pred) != len(gt):
        raise ValueError("pred and gt must have the same length")
    n = len(gt)
    out: dict[str, float] = {"accuracy": sum(p == g for p, g in zip(pred, gt, strict=True)) / n if n else 0.0}
    labels = sorted({g for g in gt if g is not None} | {p for p in pred if p is not None})
    f1s = []
    for c in labels:
        tp = sum(p == c and g == c for p, g in zip(pred, gt, strict=True))
        fp = sum(p == c and g != c for p, g in zip(pred, gt, strict=True))
        fn = sum(p != c and g == c for p, g in zip(pred, gt, strict=True))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"] = pr, rc, f1
        if any(g == c for g in gt):
            f1s.append(f1)
    out["macro_f1"] = sum(f1s) / len(f1s) if f1s else 0.0
    if pred_times is not None and gt_times is not None:
        # time error over items where the label is right and both sides carry a time
        errs = [abs(pt - gt_t) for p, g, pt, gt_t in zip(pred, gt, pred_times, gt_times, strict=True)
                if p == g and pt is not None and gt_t is not None]
        if errs:
            out["mean_time_error"] = sum(errs) / len(errs)
            out["time_error_n"] = float(len(errs))
    return out
