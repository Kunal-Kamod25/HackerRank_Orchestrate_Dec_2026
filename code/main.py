import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.campaign_agent import CampaignAgent
from agent.config import (
    AGENT_MODEL,
    CACHE_DIR,
    DATASET_DIR,
    EVAL_DIR,
    MODEL_COST_PER_1M,
    REPO_ROOT,
    TRACES_DIR,
    VLM_MODEL,
)
from agent.llm_client import OllamaLLMClient, UsageStats
from tools.db_tools import CampaignDatabase
from tools.media_tools import MediaInspector

CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def record_to_csv_row(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "case_id": record["case_id"],
        "allocations_json": _compact_json(record["allocations"]),
        "unallocated_budget_usd": record["unallocated_budget_usd"],
        "decision_metrics_json": _compact_json(record["decision_metrics"]),
        "creative_recommendations_json": _compact_json(record["creative_recommendations"]),
        "comparisons_json": _compact_json(record["comparisons"]),
        "evidence_refs_json": _compact_json(record["evidence_refs"]),
        "rationale": record["rationale"].replace("\r\n", " ").replace("\n", " ").strip(),
    }


def write_usage_report(
    usage: UsageStats,
    num_requests: int,
    elapsed_sec: float,
    out_path: Path,
    vlm_usage: Dict[str, Any] | None = None,
) -> None:
    stats = usage.to_dict()
    total_calls = sum(stats["model_calls"].values())
    total_in = sum(stats["prompt_tokens"].values())
    total_out = sum(stats["completion_tokens"].values())
    total_toks = total_in + total_out

    total_cost = 0.0
    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Requests processed:** {num_requests}",
        f"- **Total runtime:** {elapsed_sec:.2f}s ({elapsed_sec / max(1, num_requests):.2f}s / request)",
        "- **Provider:** Ollama (local GPU inference)",
        f"- **Primary agent model:** `{AGENT_MODEL}`",
        f"- **Vision-Language model (media indexing):** `{VLM_MODEL}`",
        "",
        "## Per-Model Breakdown (Scored Agent Run)",
        "",
        "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for model, calls in sorted(stats["model_calls"].items()):
        in_tok = stats["prompt_tokens"].get(model, 0)
        out_tok = stats["completion_tokens"].get(model, 0)
        tot = in_tok + out_tok
        rates = MODEL_COST_PER_1M.get(model, {"input": 0.0, "output": 0.0})
        cost = (in_tok / 1_000_000.0) * rates["input"] + (out_tok / 1_000_000.0) * rates["output"]
        total_cost += cost
        lines.append(
            f"| Ollama (local) | `{model}` | {calls} | {in_tok:,} | {out_tok:,} | {tot:,} | \\${cost:.4f} |"
        )

    if vlm_usage and vlm_usage.get("model_calls"):
        for model, calls in sorted(vlm_usage["model_calls"].items()):
            in_tok = vlm_usage["prompt_tokens"].get(model, 0)
            out_tok = vlm_usage["completion_tokens"].get(model, 0)
            tot = in_tok + out_tok
            total_calls += calls
            total_in += in_tok
            total_out += out_tok
            total_toks += tot
            lines.append(
                f"| Ollama (local VLM pre-index) | `{model}` | {calls} | {in_tok:,} | {out_tok:,} | {tot:,} | \\$0.0000 |"
            )

    avg_toks = total_toks / max(1, num_requests)
    avg_cost = total_cost / max(1, num_requests)
    lines.extend(
        [
            "",
            "## Overall Totals",
            "",
            f"- **Total model calls:** {total_calls:,}",
            f"- **Total input tokens:** {total_in:,}",
            f"- **Total output tokens:** {total_out:,}",
            f"- **Total tokens:** {total_toks:,}",
            f"- **Average tokens per request:** {avg_toks:,.1f}",
            f"- **Estimated total cost:** \\${total_cost:.4f}",
            f"- **Estimated cost per request:** \\${avg_cost:.6f}",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run(
    input_csv: Path,
    output_csv: Path,
    limit: int | None = None,
    resume: bool = False,
    save_usage: bool = True,
) -> None:
    with input_csv.open("r", encoding="utf-8") as f:
        requests = list(csv.DictReader(f))
    if limit is not None:
        requests = requests[:limit]

    db = CampaignDatabase()
    llm = OllamaLLMClient()
    media = MediaInspector(llm=llm)
    if not media.index:
        print("Media index not found; building VLM media index first...", flush=True)
        media.build_full_index()

    vlm_usage_path = CACHE_DIR / "vlm_usage.json"
    vlm_usage = json.loads(vlm_usage_path.read_text(encoding="utf-8")) if vlm_usage_path.is_file() else None

    agent = CampaignAgent(db=db, media=media, llm=llm, model=AGENT_MODEL, save_traces=True)

    ckpt_path = CACHE_DIR / f"ckpt_{output_csv.stem}.jsonl"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    completed: Dict[str, Dict[str, Any]] = {}
    if resume and ckpt_path.is_file():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed[rec["case_id"]] = rec
        print(f"Resumed {len(completed)} completed cases from {ckpt_path.name}", flush=True)
    elif ckpt_path.is_file():
        ckpt_path.unlink()

    t_start = time.perf_counter()
    rows_by_id: Dict[str, Dict[str, Any]] = dict(completed)
    total = len(requests)

    with ckpt_path.open("a", encoding="utf-8", newline="\n") as ckpt_f:
        for idx, req in enumerate(requests, 1):
            cid = req["case_id"]
            if cid in rows_by_id:
                continue
            res = agent.solve_case(req)
            csv_row = record_to_csv_row(res["record"])
            rows_by_id[cid] = csv_row
            ckpt_f.write(json.dumps(csv_row, ensure_ascii=False) + "\n")
            ckpt_f.flush()
            tr = res["trace"]
            if idx % 10 == 0 or idx == total or not tr["verifier_valid"]:
                print(
                    f"[{idx}/{total}] {cid} ({req['campaign_id']}) | "
                    f"alloc={len(res['record']['allocations'])} unalloc={res['record']['unallocated_budget_usd']} | "
                    f"valid={tr['verifier_valid']} | {tr['total_latency_sec']}s",
                    flush=True,
                )

    ordered_rows = [rows_by_id[r["case_id"]] for r in requests]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered_rows)

    elapsed_sec = time.perf_counter() - t_start
    if save_usage:
        # Aggregate exact per-case token usage across all scored traces so --resume runs are 100% complete
        full_usage = UsageStats()
        total_trace_elapsed = 0.0
        for req in requests:
            tp = TRACES_DIR / f"{req['case_id']}.json"
            if tp.is_file():
                tr = json.loads(tp.read_text(encoding="utf-8"))
                m_name = tr.get("model", AGENT_MODEL)
                full_usage.record(
                    m_name,
                    int(tr.get("prompt_tokens") or 0),
                    int(tr.get("completion_tokens") or 0),
                    float(tr.get("llm_latency_sec") or 0.0),
                )
                extra_calls = int(tr.get("llm_calls") or 1) - 1
                if extra_calls > 0:
                    full_usage.model_calls[m_name] = full_usage.model_calls.get(m_name, 0) + extra_calls
                total_trace_elapsed += float(tr.get("total_latency_sec") or 0.0)
        write_usage_report(
            full_usage if sum(full_usage.model_calls.values()) else llm.usage,
            len(requests),
            max(elapsed_sec, total_trace_elapsed),
            EVAL_DIR / "usage_report.md",
            vlm_usage=vlm_usage,
        )
    db.close()
    print(f"Wrote {len(ordered_rows)} rows to {output_csv} in {elapsed_sec:.1f}s.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Campaign Decision Agent.")
    parser.add_argument("--sample", action="store_true", help="Run on 37 sample requests instead of 500 scored requests.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of requests for quick tests.")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if available.")
    args = parser.parse_args()

    if args.sample:
        run(
            DATASET_DIR / "sample_marketing_requests.csv",
            CODE_DIR / "sample_predictions.csv",
            limit=args.limit,
            resume=args.resume,
            save_usage=False,
        )
    else:
        run(
            DATASET_DIR / "marketing_requests.csv",
            REPO_ROOT / "output.csv",
            limit=args.limit,
            resume=args.resume,
            save_usage=True,
        )


if __name__ == "__main__":
    main()
