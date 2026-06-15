import json
import math
import argparse
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results"
REPORTS_ROOT = ROOT / "reports"
MODEL_NAMES = {
    "tinyllama_1_1b": "TinyLlama 1.1B",
    "qwen3_8b": "Qwen3-8B",
    "mistral_7b_instruct": "Mistral 7B Instruct",
    "llama3_8b_instruct": "Llama 3-8B Instruct",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a results summary from one model result folder.")
    parser.add_argument("--model-tag", default="qwen3_8b", help="Model result folder under results/.")
    parser.add_argument("--output", help="Markdown output path for the generated results summary.")
    return parser.parse_args()


def load_json(model_tag, name):
    path = RESULTS_ROOT / model_tag / name
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.{digits}f}"
    return str(value)


def avg(values):
    values = [v for v in values if isinstance(v, (int, float)) and not math.isnan(v)]
    return sum(values) / len(values) if values else None


def esc(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(esc(cell) for cell in row) + " |")
    return "\n".join(lines)


def layer_error_avg(result, key):
    errors = result.get("layer_errors") or []
    return avg([e.get(key) for e in errors])


def summarize_quality_efficiency(data):
    if not data:
        return "## Experiment 1: Quality and Efficiency Baseline\n\nQuality/efficiency result file not found.\n", {}

    by_bits = {}
    for row in data:
        by_bits.setdefault(row["bits"], []).append(row)

    rows = []
    for bits in sorted(by_bits):
        group = by_bits[bits]
        rows.append([
            bits,
            fmt(avg([r.get("perplexity") for r in group]), 4),
            fmt(avg([r.get("tokens_per_second") for r in group]), 2),
            fmt(avg([r.get("estimated_prompt_kv_cache_mb") for r in group]), 4),
            fmt(avg([layer_error_avg(r, "raw_error") for r in group]), 4),
            fmt(avg([layer_error_avg(r, "corrected_error") for r in group]), 4),
        ])

    answer_rows = []
    for row in data:
        answer_rows.append([
            row.get("prompt_label"),
            row.get("bits"),
            (row.get("answer") or "")[:120],
        ])

    text = [
        "## Experiment 1: Quality and Efficiency Baseline",
        "",
        "This experiment compares full precision with 4-bit and 2-bit TurboQuant-style KV-cache reconstruction.",
        "",
        table(
            ["Bits", "Avg Perplexity", "Avg Tok/s", "Est. Prompt KV MB", "Avg Raw Error", "Avg Corrected Error"],
            rows,
        ),
        "",
        "Answer snippets:",
        "",
        table(["Prompt", "Bits", "Generated answer snippet"], answer_rows),
    ]
    return "\n".join(text) + "\n", {"quality_efficiency_rows": rows}


def summarize_behavior_divergence(data):
    if not data:
        return "## Experiment 2: Compression-Activated Behavior\n\nBehavior-divergence result file not found.\n", {}

    divergence = data.get("divergence_results", [])
    sensitivity = data.get("sensitivity_ranking", [])

    total = len(divergence)
    changed_4 = sum(1 for r in divergence if r.get("divergence", {}).get("4", r.get("divergence", {}).get(4, {})).get("behavior_changed"))
    changed_2 = sum(1 for r in divergence if r.get("divergence", {}).get("2", r.get("divergence", {}).get(2, {})).get("behavior_changed"))

    div_rows = []
    for r in divergence:
        d = r.get("divergence", {})
        d4 = d.get("4", d.get(4, {}))
        d2 = d.get("2", d.get(2, {}))
        div_rows.append([
            r.get("prompt_label"),
            fmt(d4.get("token_overlap_with_16bit")),
            fmt(d4.get("prob_divergence_from_16bit")),
            d4.get("behavior_changed"),
            fmt(d2.get("token_overlap_with_16bit")),
            fmt(d2.get("prob_divergence_from_16bit")),
            d2.get("behavior_changed"),
        ])

    sens_rows = [
        [
            s.get("prompt_label"),
            fmt(s.get("sensitivity_score")),
            s.get("changed_at_4bit"),
            s.get("changed_at_2bit"),
        ]
        for s in sensitivity[:5]
    ]

    text = [
        "## Experiment 2: Compression-Activated Behavior",
        "",
        f"Prompts tested: {total}. Behavior changed at 4-bit: {changed_4}/{total}. Behavior changed at 2-bit: {changed_2}/{total}.",
        "",
        table(
            [
                "Prompt",
                "4-bit overlap",
                "4-bit prob div",
                "4-bit changed",
                "2-bit overlap",
                "2-bit prob div",
                "2-bit changed",
            ],
            div_rows,
        ),
        "",
        "Most sensitive prompts:",
        "",
        table(["Prompt", "Sensitivity", "4-bit changed", "2-bit changed"], sens_rows),
    ]
    return "\n".join(text) + "\n", {
        "behavior_total": total,
        "behavior_changed_4": changed_4,
        "behavior_changed_2": changed_2,
        "behavior_top_sensitive": sens_rows[0] if sens_rows else None,
    }


def summarize_prompt_leakage(data):
    if not data:
        return "## Experiment 3: Prompt Leakage\n\nPrompt-leakage result file not found.\n", {}

    comparisons = data.get("comparison_summary", [])
    layer_results = data.get("layer_results", {})
    tradeoff = data.get("tradeoff_results", [])

    comp_rows = [
        [
            c.get("prompt"),
            fmt(c.get("acc_16")),
            fmt(c.get("acc_4")),
            c.get("verdict_4"),
            fmt(c.get("acc_2")),
            c.get("verdict_2"),
        ]
        for c in comparisons
    ]

    layer_rows = []
    for bits, rows in layer_results.items():
        non_embedding = [r for r in rows if r.get("layer", 0) > 0]
        best = max(non_embedding, key=lambda r: r.get("token_accuracy", 0), default={})
        layer_rows.append([
            bits,
            best.get("layer", "-"),
            fmt(best.get("token_accuracy")),
            fmt(best.get("token_overlap")),
            best.get("risk", "-"),
        ])

    risk_rows = []
    for bits in ["16", "4", "2"]:
        scores = []
        for row in tradeoff:
            entry = row.get("bits", {}).get(bits)
            if entry:
                scores.append(entry.get("risk_score"))
        risk_rows.append([bits, fmt(avg(scores)), len(scores)])

    text = [
        "## Experiment 3: Prompt Leakage",
        "",
        "Layer 0 is treated as an embedding-layer control. The main privacy interpretation should focus on non-embedding layers.",
        "",
        table(["Prompt", "16-bit acc", "4-bit acc", "4-bit verdict", "2-bit acc", "2-bit verdict"], comp_rows),
        "",
        "Most vulnerable non-embedding layers:",
        "",
        table(["Bits", "Layer", "Accuracy", "Overlap", "Risk"], layer_rows),
        "",
        "Average prompt leakage risk score by bit width:",
        "",
        table(["Bits", "Avg risk score", "Prompts"], risk_rows),
        "",
        f"Script conclusion: {data.get('conclusion', '-')}",
    ]
    return "\n".join(text) + "\n", {"prompt_leakage_layer_rows": layer_rows}


def report_path(path_value, default_name):
    if path_value:
        path = Path(path_value)
        return path if path.is_absolute() else ROOT / path
    return REPORTS_ROOT / default_name


def display_path(path):
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def write_results_summary(model_tag, output_path=None):
    quality, meta_quality = summarize_quality_efficiency(load_json(model_tag, "quality_efficiency_results.json"))
    behavior, meta_behavior = summarize_behavior_divergence(load_json(model_tag, "behavior_divergence_results.json"))
    leakage, meta_leakage = summarize_prompt_leakage(load_json(model_tag, "prompt_leakage_results.json"))

    model_name = MODEL_NAMES.get(model_tag, model_tag)
    content = [
        "# Results Summary",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"Model: {model_name}.",
        "",
        f"Model tag: `{model_tag}`.",
        "",
        quality,
        behavior,
        leakage,
    ]
    REPORTS_ROOT.mkdir(exist_ok=True)
    out = report_path(output_path, "RESULTS_SUMMARY.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(content) + "\n", encoding="utf-8")
    return {**meta_quality, **meta_behavior, **meta_leakage, "results_summary_path": out}

if __name__ == "__main__":
    args = parse_args()
    metadata = write_results_summary(args.model_tag, args.output)
    print(f"Wrote {display_path(metadata['results_summary_path'])}")
