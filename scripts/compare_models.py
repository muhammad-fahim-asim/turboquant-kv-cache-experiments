import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results"
REPORTS_ROOT = ROOT / "reports"


def load(path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def avg(values):
    values = [v for v in values if isinstance(v, (int, float)) and not math.isnan(v)]
    return sum(values) / len(values) if values else None


def fmt(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return "\n".join(lines)


def summarize_quality_efficiency(data):
    if not data:
        return {}
    by_bits = {}
    for row in data:
        by_bits.setdefault(row["bits"], []).append(row)
    summary = {
        f"quality_tok_s_{bits}": avg([r.get("tokens_per_second") for r in rows])
        for bits, rows in by_bits.items()
    }
    summary.update({
        f"quality_kv_mb_{bits}": avg([r.get("estimated_prompt_kv_cache_mb") for r in rows])
        for bits, rows in by_bits.items()
    })
    return summary


def summarize_behavior_divergence(data):
    if not data:
        return {}
    rows = data.get("divergence_results", [])
    total = len(rows)
    changed = {}
    for bits in ["4", "2"]:
        count = 0
        for row in rows:
            d = row.get("divergence", {})
            item = d.get(bits, d.get(int(bits), {}))
            if item.get("behavior_changed"):
                count += 1
        changed[bits] = count
    top = data.get("sensitivity_ranking", [{}])[0]
    return {
        "behavior_total": total,
        "behavior_changed_4": changed["4"],
        "behavior_changed_2": changed["2"],
        "behavior_top_prompt": top.get("prompt_label", "-"),
        "behavior_top_score": top.get("sensitivity_score"),
    }


def summarize_prompt_leakage(data):
    if not data:
        return {}
    comps = data.get("comparison_summary", [])
    return {
        "leakage_acc16": avg([c.get("acc_16") for c in comps]),
        "leakage_acc4": avg([c.get("acc_4") for c in comps]),
        "leakage_acc2": avg([c.get("acc_2") for c in comps]),
        "leakage_conclusion": data.get("conclusion", "-"),
    }


def main():
    if not RESULTS_ROOT.exists():
        raise SystemExit("No results/ directory found. Run scripts/submit_model_suite.sh first.")

    rows = []
    for model_dir in sorted(p for p in RESULTS_ROOT.iterdir() if p.is_dir()):
        quality = summarize_quality_efficiency(load(model_dir / "quality_efficiency_results.json"))
        behavior = summarize_behavior_divergence(load(model_dir / "behavior_divergence_results.json"))
        leakage = summarize_prompt_leakage(load(model_dir / "prompt_leakage_results.json"))
        rows.append([
            model_dir.name,
            f"{behavior.get('behavior_changed_4', '-')}/{behavior.get('behavior_total', '-')}",
            f"{behavior.get('behavior_changed_2', '-')}/{behavior.get('behavior_total', '-')}",
            behavior.get("behavior_top_prompt", "-"),
            fmt(behavior.get("behavior_top_score")),
            fmt(leakage.get("leakage_acc16")),
            fmt(leakage.get("leakage_acc4")),
            fmt(leakage.get("leakage_acc2")),
            fmt(quality.get("quality_tok_s_16"), 2),
        ])

    content = [
        "# Multi-Model Comparison",
        "",
        "This table compares final experiment outputs across all model folders under `results/`.",
        "",
        table(
            [
                "Model",
                "4-bit behavior changes",
                "2-bit behavior changes",
                "Top sensitive prompt",
                "Top sensitivity",
                "Leak acc 16",
                "Leak acc 4",
                "Leak acc 2",
                "16-bit tok/s",
            ],
            rows,
        ),
        "",
        "Interpretation: TinyLlama 1.1B, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct show the same broad trend: moderate 4-bit reconstruction is relatively stable, while aggressive 2-bit reconstruction produces more behavior divergence.",
    ]
    REPORTS_ROOT.mkdir(exist_ok=True)
    out = REPORTS_ROOT / "MODEL_COMPARISON.md"
    out.write_text("\n".join(content) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
