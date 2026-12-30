"""Paired cluster-bootstrap comparison CLI between two evaluation run JSON artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.metrics import format_markdown_table, paired_bootstrap_delta


def _extract_suite(payload: dict[str, Any], suite: str | None) -> tuple[str, dict[str, Any]]:
    if "per_item" in payload and (
        suite is None or payload.get("metadata", {}).get("suite") == suite
    ):
        return str(payload.get("metadata", {}).get("suite") or suite or "unknown"), payload
    suites = payload.get("suites") or {}
    if suite and suite in suites:
        return suite, suites[suite]
    if len(suites) == 1:
        only_name = next(iter(suites))
        return only_name, suites[only_name]
    raise ValueError(f"Cannot select suite {suite!r}; available suites: {sorted(suites.keys())}")


def compare_runs(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
    *,
    suite: str | None = None,
    config_key: str | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare paired `per_item` metrics from `run_a` (baseline) vs `run_b` (candidate)."""
    name_a, data_a = _extract_suite(run_a, suite)
    name_b, data_b = _extract_suite(run_b, suite or name_a)
    if name_a != name_b:
        raise ValueError(f"Suite mismatch: {name_a!r} vs {name_b!r}")

    items_a: list[dict[str, Any]] = list(data_a.get("per_item") or [])
    items_b: list[dict[str, Any]] = list(data_b.get("per_item") or [])
    if config_key is not None:
        items_a = [
            r for r in items_a if str(r.get("config") or r.get("strategy") or "") == config_key
        ]
        items_b = [
            r for r in items_b if str(r.get("config") or r.get("strategy") or "") == config_key
        ]

    def _row_key(row: dict[str, Any]) -> tuple[str, str]:
        cfg = str(row.get("config") or row.get("strategy") or row.get("method") or "default")
        iid = str(row.get("item_id") or row.get("question_id") or row.get("paper_id") or "")
        return (cfg, iid)

    map_a = {_row_key(r): r for r in items_a}
    map_b = {_row_key(r): r for r in items_b}
    shared_keys = sorted(set(map_a) & set(map_b))
    if not shared_keys:
        return {
            "suite": name_a,
            "shared_items": 0,
            "comparisons": {},
            "markdown": "_No overlapping per_item keys._",
        }

    metric_keys = sorted(
        {
            k
            for key in shared_keys
            for k, v in (map_a[key].get("scores") or {}).items()
            if isinstance(v, (int, float))
            and isinstance((map_b[key].get("scores") or {}).get(k), (int, float))
        }
    )

    comparisons: dict[str, dict[str, Any]] = {}
    rows: list[list[str]] = []
    for mk in metric_keys:
        vals_a = [float(map_a[k]["scores"][mk]) for k in shared_keys]
        vals_b = [float(map_b[k]["scores"][mk]) for k in shared_keys]
        groups = [
            str(map_a[k].get("paper_id") or map_a[k].get("group") or k[1]) for k in shared_keys
        ]
        res = paired_bootstrap_delta(
            vals_a, vals_b, groups=groups, n_resamples=n_resamples, seed=seed
        )
        comparisons[mk] = res
        flag = "within noise" if res["within_noise"] else "significant"
        rows.append(
            [
                mk,
                f"{res['delta']:+.4f}",
                f"[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]",
                str(res["n_items"]),
                str(res["n_clusters"]),
                flag,
            ]
        )

    md = format_markdown_table(
        ["Metric", "Delta (B - A)", "95% Paired CI", "Items", "Clusters", "Verdict"],
        rows,
    )
    return {
        "suite": name_a,
        "config": config_key or "all",
        "shared_items": len(shared_keys),
        "comparisons": comparisons,
        "markdown": md,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired cluster-bootstrap comparison of two eval runs."
    )
    parser.add_argument("run_a", type=Path, help="Baseline run JSON")
    parser.add_argument("run_b", type=Path, help="Candidate run JSON")
    parser.add_argument("--suite", default=None)
    parser.add_argument("--config", default=None, dest="config_key")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    payload_a = json.loads(args.run_a.read_text(encoding="utf-8"))
    payload_b = json.loads(args.run_b.read_text(encoding="utf-8"))
    res = compare_runs(
        payload_a,
        payload_b,
        suite=args.suite,
        config_key=args.config_key,
        n_resamples=args.resamples,
        seed=args.seed,
    )
    print(res["markdown"])
    if args.out:
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
