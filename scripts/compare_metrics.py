#!/usr/bin/env python3
"""
A/B comparison script for latency and quality metrics.

Usage:
    python scripts/compare_metrics.py \
        baseline_metrics.json \
        kernel_latency.csv \
        frame_latency.csv

Compares new measurements against baseline and reports
improvements/regressions.
"""

import csv
import json
import math
from pathlib import Path
import sys


def fv(v):
    if v in (None, ""):
        return math.nan
    try:
        return float(v)
    except Exception:
        return math.nan


def stats(vals):
    vals = [x for x in vals if not math.isnan(x)]
    if not vals:
        return None
    vals = sorted(vals)

    def pct(p):
        i = (len(vals) - 1) * p
        lo, hi = int(math.floor(i)), int(math.ceil(i))
        if lo == hi:
            return vals[lo]
        return vals[lo] * (hi - i) + vals[hi] * (i - lo)

    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 3),
        "p50": round(pct(0.5), 3),
        "p90": round(pct(0.9), 3),
        "p95": round(pct(0.95), 3),
        "p99": round(pct(0.99), 3),
        "max": round(max(vals), 3),
        "min": round(min(vals), 3),
        "std": round(
            (sum((x - sum(vals) / len(vals)) ** 2 for x in vals) / len(vals))
            ** 0.5,
            3,
        ),
    }


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def compute_new_metrics(kernel_csv, frame_csv):
    k = load_csv(kernel_csv)
    fr = load_csv(frame_csv)
    n = min(len(k), len(fr))
    k = k[:n]
    fr = fr[:n]

    metrics = {"total_frames": n, "latency": {}, "quality": {}}

    for col in ["total_ms", "processing_ms", "transfer_ms", "fc_ms"]:
        s = stats([fv(r.get(col)) for r in fr])
        if s:
            metrics["latency"][f"frame_{col}"] = s

    for col in [
        "total_kernel_ms",
        "pre_process_ms",
        "get_features_ms",
        "lk_ms",
        "post_lk_update_ms",
        "outlier_filter_ms",
        "filter_ms",
    ]:
        s = stats([fv(r.get(col)) for r in k])
        if s:
            metrics["latency"][f"kernel_{col}"] = s

    from collections import Counter

    reasons = Counter((r.get("exit_reason") or "unknown") for r in k)
    metrics["quality"]["exit_reason_distribution"] = dict(reasons)
    metrics["quality"]["exit_reason_pct"] = {
        r: round(100 * c / n, 2) for r, c in reasons.items()
    }

    for col in [
        "lk_valid_count",
        "flow_vectors_count",
        "tracked_after_update_count",
        "corners0_count",
    ]:
        s = stats([fv(r.get(col)) for r in k])
        if s:
            metrics["quality"][col] = s

    topup_requested = sum(1 for r in k if fv(r.get("topup_requested")) == 1)
    topup_budget_limited = sum(
        1 for r in k if fv(r.get("topup_budget_limited")) == 1
    )
    metrics["quality"]["topup_requested_pct"] = round(
        100 * topup_requested / n, 2
    )
    metrics["quality"]["topup_budget_limited_pct"] = round(
        100 * topup_budget_limited / n, 2
    )

    fallback_count = sum(1 for r in k if fv(r.get("fallback_used")) == 1)
    reset_count = sum(1 for r in k if fv(r.get("tracking_reset")) == 1)
    metrics["quality"]["fallback_used_pct"] = round(
        100 * fallback_count / n, 2
    )
    metrics["quality"]["tracking_reset_pct"] = round(100 * reset_count / n, 2)

    return metrics


def compare_metrics(baseline, new_metrics):
    print("=" * 60)
    print("A/B COMPARISON REPORT")
    print("=" * 60)
    print(
        f"Baseline frames: {baseline['total_frames']}, "
        f"New frames: {new_metrics['total_frames']}"
    )
    print()

    print("--- LATENCY COMPARISON (lower is better) ---")
    key_latency = [
        "frame_total_ms",
        "kernel_total_kernel_ms",
        "kernel_get_features_ms",
        "kernel_post_lk_update_ms",
    ]
    for key in key_latency:
        b = baseline["latency"].get(key)
        n = new_metrics["latency"].get(key)
        if b and n:
            for metric in ["mean", "p95", "p99", "max"]:
                bv = b[metric]
                nv = n[metric]
                diff = nv - bv
                pct = (diff / bv * 100) if bv != 0 else 0
                sign = "+" if diff > 0 else ""
                status = (
                    "WORSE" if diff > 0 else "BETTER" if diff < 0 else "SAME"
                )
                print(
                    f"  {key}.{metric}: {bv: .2f} -> {nv: .2f} "
                    f"({sign}{diff: .2f}, {sign}{pct: .1f}%) [{status}]"
                )
        print()

    print("--- QUALITY COMPARISON ---")
    b_exit = baseline["quality"].get("exit_reason_pct", {})
    n_exit = new_metrics["quality"].get("exit_reason_pct", {})

    for reason in ["ok", "track_failed_fallback", "track_failed_reset"]:
        bv = b_exit.get(reason, 0)
        nv = n_exit.get(reason, 0)
        diff = nv - bv
        if reason == "ok":
            status = "BETTER" if diff > 0 else "WORSE" if diff < 0 else "SAME"
        else:
            status = "WORSE" if diff > 0 else "BETTER" if diff < 0 else "SAME"
        print(f"  {reason}: {bv: .1f}% -> {nv: .1f}% [{status}]")

    print()
    print("--- BUDGET EFFECTIVENESS ---")
    budget_limited = new_metrics["quality"].get("topup_budget_limited_pct", 0)
    print(f"  topup_budget_limited: {budget_limited: .1f}% of frames")

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    b_p95 = baseline["latency"].get("frame_total_ms", {}).get("p95", 0)
    n_p95 = new_metrics["latency"].get("frame_total_ms", {}).get("p95", 0)
    b_ok = b_exit.get("ok", 0)
    n_ok = n_exit.get("ok", 0)

    latency_improved = n_p95 < b_p95
    quality_maintained = n_ok >= b_ok * 0.95

    print(f"Latency P95: {'IMPROVED' if latency_improved else 'NOT IMPROVED'}")
    print(f"Quality maintained: {'YES' if quality_maintained else 'NO'}")
    status = "SUCCESS"
    if not latency_improved or not quality_maintained:
        status = "NEEDS REVIEW"
    print(f"Overall: {status}")


def main():
    if len(sys.argv) < 4:
        print(
            "Usage: python compare_metrics.py "
            "baseline_metrics.json kernel_latency.csv frame_latency.csv"
        )
        sys.exit(1)

    baseline_path = Path(sys.argv[1])
    kernel_csv = Path(sys.argv[2])
    frame_csv = Path(sys.argv[3])

    if not baseline_path.exists():
        print(f"Baseline not found: {baseline_path}")
        sys.exit(1)

    if not kernel_csv.exists() or not frame_csv.exists():
        print("CSV files not found")
        sys.exit(1)

    with open(baseline_path) as f:
        baseline = json.load(f)

    new_metrics = compute_new_metrics(kernel_csv, frame_csv)
    compare_metrics(baseline, new_metrics)


if __name__ == "__main__":
    main()
