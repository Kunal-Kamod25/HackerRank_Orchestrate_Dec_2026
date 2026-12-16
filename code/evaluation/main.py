import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.config import CACHE_DIR, DATASET_DIR, EVAL_MODEL, REPO_ROOT, TRACES_DIR
from agent.llm_client import OllamaLLMClient
from agent.prompts import EVALUATOR_SYSTEM_PROMPT
from agent.verifier import verify_case_output
from tools.db_tools import CampaignDatabase


def evaluate_case(
    req: Dict[str, str],
    csv_row: Dict[str, str],
    db: CampaignDatabase,
    llm: OllamaLLMClient | None = None,
    use_llm_judge: bool = True,
) -> Dict[str, Any]:
    cid = req["case_id"]
    evidence = db.build_case_evidence(req)
    record = {
        "case_id": cid,
        "allocations": json.loads(csv_row["allocations_json"]),
        "unallocated_budget_usd": float(csv_row["unallocated_budget_usd"]),
        "decision_metrics": json.loads(csv_row["decision_metrics_json"]),
        "creative_recommendations": json.loads(csv_row["creative_recommendations_json"]),
        "comparisons": json.loads(csv_row["comparisons_json"]),
        "evidence_refs": json.loads(csv_row["evidence_refs_json"]),
        "rationale": csv_row["rationale"],
    }

    # 1. Deterministic Evidence & Decision checks
    det_ok, det_issues = verify_case_output(evidence, record)
    evidence_ok = len(record["evidence_refs"]) > 0 and not any("source_id" in i for i in det_issues)
    decision_ok = det_ok

    # Check A/B comparison coverage
    ab_ids_expected = {ab["comparison_id"] for ab in evidence["ab_comparisons"]}
    ab_ids_present = {
        c.get("comparison_id") for c in record["comparisons"] if c.get("status") == "analyzed"
    }
    if not ab_ids_expected.issubset(ab_ids_present):
        det_issues.append(f"Missing analyzed A/B comparisons: {sorted(ab_ids_expected - ab_ids_present)}")

    # Check trace presence
    trace_path = TRACES_DIR / f"{cid}.json"
    trace_ok = trace_path.is_file()
    if not trace_ok:
        det_issues.append("Missing agent trace file")

    reasoning_ok = len(det_issues) == 0
    judge_note = "Deterministic checks passed."

    # 2. LLM-as-judge audit for semantic alignment & reasoning quality
    if use_llm_judge and llm is not None:
        dm_summary = ", ".join(
            f"{m['ad_variant_id']}@{m['scope']['scope_id']}(pri={m['primary']['value']},sec={m['secondary']['value']}%,meets={m['secondary']['meets_limit']})"
            for m in record["decision_metrics"][:8]
        )
        judge_prompt = (
            f"CASE: {cid} ({req['campaign_id']}) | objective={req['objective']} | budget=${req['budget_usd']} | "
            f"limit={req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%\n"
            f"QUESTION: {req['question'][:450]}\n"
            f"METRICS: {dm_summary}\n"
            f"ALLOCATIONS: {csv_row['allocations_json']} | UNALLOCATED: {csv_row['unallocated_budget_usd']}\n"
            f"CREATIVE_RECS: {csv_row['creative_recommendations_json'][:350]}\n"
            f"COMPARISONS: {csv_row['comparisons_json'][:350]}\n"
            f"EVIDENCE_REFS_COUNT: {len(record['evidence_refs'])} (all source IDs verified={evidence_ok})\n"
            f"RATIONALE: {csv_row['rationale']}\n"
            f"DETERMINISTIC_CHECKS_OK: {det_ok} | ISSUES: {det_issues}"
        )
        try:
            res = llm.chat_json(
                model=EVAL_MODEL,
                system_prompt=EVALUATOR_SYSTEM_PROMPT,
                user_prompt=judge_prompt,
                temperature=0.0,
                num_predict=130,
                num_ctx=2048,
                retries=1,
            )
            jp = res["parsed"]
            reasoning_ok = reasoning_ok and bool(jp.get("reasoning_ok", True))
            judge_note = str(jp.get("reason") or judge_note)
            if not (evidence_ok and decision_ok):
                verdict = "FAIL"
            elif not reasoning_ok or str(jp.get("verdict") or "").upper() == "WARN":
                verdict = "WARN"
            else:
                verdict = "PASS"
        except Exception as exc:
            verdict = "PASS" if det_ok else "FAIL"
            judge_note = f"Deterministic={'PASS' if det_ok else 'FAIL'}; LLM judge skipped ({exc})."
    else:
        verdict = "PASS" if (evidence_ok and reasoning_ok and decision_ok) else "FAIL"
        if det_issues:
            judge_note = "; ".join(det_issues)

    return {
        "case_id": cid,
        "verdict": verdict,
        "evidence_ok": evidence_ok,
        "reasoning_ok": reasoning_ok,
        "decision_ok": decision_ok,
        "reason": judge_note.replace("\n", " ").strip(),
        "issues": det_issues,
    }


def run_evaluation(
    requests_csv: Path,
    predictions_csv: Path,
    out_md: Path,
    use_llm_judge: bool = True,
    limit: int | None = None,
) -> None:
    with requests_csv.open("r", encoding="utf-8") as f:
        reqs = list(csv.DictReader(f))
    with predictions_csv.open("r", encoding="utf-8") as f:
        preds = {r["case_id"]: r for r in csv.DictReader(f)}

    if limit is not None:
        reqs = reqs[:limit]

    db = CampaignDatabase()
    llm = OllamaLLMClient() if use_llm_judge else None
    ckpt_path = CACHE_DIR / f"ckpt_{out_md.stem}.jsonl"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.is_file():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                cached[item["case_id"]] = item

    results: List[Dict[str, Any]] = []
    with ckpt_path.open("a", encoding="utf-8", newline="\n") as ckpt_f:
        for i, req in enumerate(reqs, 1):
            cid = req["case_id"]
            if cid in cached:
                results.append(cached[cid])
                continue
            if cid not in preds:
                ev = {
                    "case_id": cid,
                    "verdict": "FAIL",
                    "evidence_ok": False,
                    "reasoning_ok": False,
                    "decision_ok": False,
                    "reason": "Missing prediction row in output CSV.",
                    "issues": ["Missing row"],
                }
            else:
                ev = evaluate_case(req, preds[cid], db, llm=llm, use_llm_judge=use_llm_judge)
            results.append(ev)
            ckpt_f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            ckpt_f.flush()
            if i % 25 == 0 or i == len(reqs):
                print(f"[Eval {i}/{len(reqs)}] {cid}: {ev['verdict']}", flush=True)

    db.close()

    pass_cnt = sum(1 for r in results if r["verdict"] == "PASS")
    warn_cnt = sum(1 for r in results if r["verdict"] == "WARN")
    fail_cnt = sum(1 for r in results if r["verdict"] == "FAIL")

    lines = [
        "# Whole-Agent Evaluation Report",
        "",
        f"- **Evaluated requests:** {len(results)}",
        f"- **PASS:** {pass_cnt} ({100.0 * pass_cnt / max(1, len(results)):.1f}%)",
        f"- **WARN:** {warn_cnt}",
        f"- **FAIL:** {fail_cnt}",
        f"- **LLM-as-judge enabled:** {use_llm_judge} (`{EVAL_MODEL}`)",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Reason & Relevant Steps |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        e_s = "OK" if r["evidence_ok"] else "FAIL"
        r_s = "OK" if r["reasoning_ok"] else "FAIL"
        d_s = "OK" if r["decision_ok"] else "FAIL"
        reason = r["reason"].replace("|", "/")
        lines.append(f"| `{r['case_id']}` | **{r['verdict']}** | {e_s} | {r_s} | {d_s} | {reason} |")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote evaluation report ({pass_cnt} PASS, {warn_cnt} WARN, {fail_cnt} FAIL) to {out_md}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated campaign plans.")
    parser.add_argument("--sample", action="store_true", help="Evaluate sample_predictions.csv against sample_marketing_requests.csv.")
    parser.add_argument("--no-llm-judge", action="store_true", help="Run deterministic checks only without LLM judge.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.sample:
        run_evaluation(
            DATASET_DIR / "sample_marketing_requests.csv",
            CODE_DIR / "sample_predictions.csv",
            CODE_DIR / "evaluation" / "sample_evaluation.md",
            use_llm_judge=not args.no_llm_judge,
            limit=args.limit,
        )
    else:
        run_evaluation(
            DATASET_DIR / "marketing_requests.csv",
            REPO_ROOT / "output.csv",
            CODE_DIR / "evaluation" / "evaluation.md",
            use_llm_judge=not args.no_llm_judge,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
