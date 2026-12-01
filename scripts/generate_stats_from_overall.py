import json
import csv
import argparse
from pathlib import Path
from typing import Dict, Any, List


def load_overall(overall_path: Path) -> List[Dict[str, Any]]:
    if not overall_path.exists():
        raise FileNotFoundError(f"overall_results.json not found at: {overall_path}")
    with open(overall_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("overall_results.json is not a list")
    return data


def write_overall_run_stats(results: List[Dict[str, Any]], out_dir: Path) -> None:
    total_tests = len(results)
    successful = sum(1 for r in results if (r.get("status") == "success"))
    blocked = sum(1 for r in results if (r.get("status") == "blocked"))
    failed = sum(1 for r in results if (r.get("status") == "error"))
    adapted_tests = sum(1 for r in results if (r.get("ux_adaptations") and len(r.get("ux_adaptations") or []) > 0))

    # LLM usage totals
    total_cost = 0.0
    total_tokens = 0
    for r in results:
        for m in (r.get("llm_metrics") or []):
            total_cost += float(m.get("cost", 0.0) or 0.0)
            total_tokens += int(m.get("total_tokens", 0) or 0)

    out_path = out_dir / "overall_run_stats.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["total_tests", total_tests])
        w.writerow(["successful_tests", successful])
        w.writerow(["blocked_tests", blocked])
        w.writerow(["failed_tests", failed])
        w.writerow(["adapted_tests", adapted_tests])
        w.writerow(["total_llm_cost", f"{total_cost:.4f}"])
        w.writerow(["total_llm_tokens", total_tokens])


def write_overall_model_stats(results: List[Dict[str, Any]], out_dir: Path) -> None:
    per_model: Dict[str, Dict[str, float]] = {}
    for r in results:
        for m in (r.get("llm_metrics") or []):
            model = str(m.get("model", "unknown"))
            d = per_model.setdefault(model, {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "total_cost": 0.0,
                "sum_resp_time": 0.0,
            })
            d["calls"] += 1
            d["prompt_tokens"] += int(m.get("prompt_tokens", 0) or 0)
            d["completion_tokens"] += int(m.get("completion_tokens", 0) or 0)
            d["total_tokens"] += int(m.get("total_tokens", 0) or 0)
            d["total_cost"] += float(m.get("cost", 0.0) or 0.0)
            d["sum_resp_time"] += float(m.get("response_time", 0.0) or 0.0)

    out_path = out_dir / "overall_model_stats.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "calls", "prompt_tokens", "completion_tokens", "total_tokens", "total_cost", "avg_response_time"])
        for model in sorted(per_model.keys()):
            d = per_model[model]
            calls = int(d["calls"])
            avg_rt = (d["sum_resp_time"] / calls) if calls else 0.0
            w.writerow([
                model,
                calls,
                int(d["prompt_tokens"]),
                int(d["completion_tokens"]),
                int(d["total_tokens"]),
                f"{d['total_cost']:.4f}",
                f"{avg_rt:.3f}"
            ])


def write_overall_profile_stats(results: List[Dict[str, Any]], out_dir: Path) -> None:
    profile_delta: Dict[str, Dict[str, float]] = {}
    for r in results:
        tc = r.get("test_case") or {}
        profile = str(tc.get("ux_profile", "") or "")
        if not profile:
            continue
        base_m = r.get("baseline_metrics") or {}
        adap_m = r.get("adapted_metrics") or {}
        # Some tests may not have adapted metrics
        if not base_m or not adap_m:
            continue
        base = base_m.get("accessibility_score", None)
        adap = adap_m.get("accessibility_score", None)
        if base is None or adap is None:
            continue
        d = profile_delta.setdefault(profile, {"count": 0, "sum_delta": 0.0})
        d["count"] += 1
        try:
            d["sum_delta"] += (float(adap) - float(base))
        except Exception:
            pass

    out_path = out_dir / "overall_profile_stats.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ux_profile", "n_with_adapted_metrics", "mean_accessibility_delta"])
        for prof in sorted(profile_delta.keys()):
            d = profile_delta[prof]
            n = int(d["count"])
            mean_delta = (d["sum_delta"] / n) if n else 0.0
            w.writerow([prof, n, f"{mean_delta:.3f}"])


def main() -> int:
    p = argparse.ArgumentParser(description="Generate statistical CSVs from existing overall_results.json")
    p.add_argument("--rundir", type=str, required=True, help="Run directory containing overall_results.json")
    args = p.parse_args()

    out_dir = Path(args.rundir).resolve()
    overall_path = out_dir / "overall_results.json"
    results = load_overall(overall_path)

    write_overall_run_stats(results, out_dir)
    write_overall_model_stats(results, out_dir)
    write_overall_profile_stats(results, out_dir)

    print(f"Saved statistical CSVs in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())