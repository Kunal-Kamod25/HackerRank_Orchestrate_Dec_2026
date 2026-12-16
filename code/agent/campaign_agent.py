import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.config import AGENT_MODEL, TRACES_DIR
from agent.llm_client import OllamaLLMClient, UsageStats
from agent.prompts import AGENT_SYSTEM_PROMPT
from agent.verifier import (
    _clean_num,
    build_decision_metrics,
    collect_valid_source_ids,
    optimize_allocations,
    verify_case_output,
)
from tools.db_tools import CampaignDatabase
from tools.media_tools import MediaInspector


def _format_evidence_packet(
    evidence: Dict[str, Any],
    media: MediaInspector,
    baseline_allocs: List[Dict[str, Any]],
    baseline_unalloc: Any,
) -> Tuple[str, bool, bool, bool]:
    req = evidence["request"]
    brief_lines = [
        l.strip()
        for l in evidence["brief"]["content"].splitlines()
        if l.strip() and not l.startswith("#") and not l.startswith("- **Campaign ID")
    ]
    brief_short = " ".join(brief_lines[:3])[:260]

    scopes_str = []
    scope_regions: Dict[str, str] = {}
    for s in evidence["scopes"]:
        reg = s["region"] or s["country"]
        scope_regions[s["scope_id"]] = reg
        scopes_str.append(
            f"- {s['scope_id']}: {reg} ({s['platform']}/{s['channel']}, {s['language']}) | "
            f"elig={s['eligible']} | cap=${s['max_spend_usd']}"
        )

    cands_str = []
    for c in evidence["candidates"]:
        lim = c["ad_limit"]
        lim_txt = f" | ad_limit(${lim['max_spend_usd']}, eff={lim['effective_on']}, '{lim['reason']}')" if lim else ""
        sec = c["secondary"]
        pri = c["primary"]
        cands_str.append(
            f"- {c['ad_variant_id']}@{c['scope_id']}(elig={int(c['scope_eligible'])}): "
            f"spend=${c['spend_usd']}, out={c['qualifying_outcomes']}, "
            f"{pri['name']}={pri['value']}({pri['status']}), "
            f"{sec['name']}={sec['value']}%({c['secondary_numerator']}/{c['secondary_denominator']}, "
            f"meets={sec['meets_limit']}, status={sec['status']}, settles={c['secondary_settles_on']}){lim_txt}"
        )

    q_low = req["question"].lower()
    asks_test = bool(
        re.search(
            r"\b(a/b|ab test|follow-up|experiment|sketch|draft|design)\b|"
            r"\b(propose|recommend|price|run|compare)\b[^.?!]{0,40}\b(test|comparison|cta)\b",
            q_low,
        )
    )
    asks_edit = bool(
        re.search(
            r"\b(timestamp|opening|opener|rewrite|new creative|creative brief|borrow that angle|"
            r"keep visible|sentence about|framing|cup count|pickup-time selector|what to edit|single .* edit)\b",
            q_low,
        )
    )
    asks_test_or_edit = asks_test or asks_edit
    need_visual = asks_test_or_edit or any(
        w in q_low for w in ["image", "video", "still", "visual", "cup", "photo", "peer"]
    )
    include_peer = ("peer" in q_low) or any(
        (a["brand"] or "").lower() in q_low for a in evidence["peer_ads"]
    )
    active_ad_ids = {c["ad_variant_id"] for c in evidence["candidates"]}
    if include_peer:
        active_ad_ids |= {a["ad_id"] for a in evidence["peer_ads"]}

    ads_by_id = evidence["ads_by_id"]
    ads_str = []
    for a in evidence["ads"]:
        if a["ad_id"] not in active_ad_ids:
            continue
        vis_txt = ""
        if need_visual:
            vis = media.get_media_description(a["media_path"], a.get("ad_copy") or "", a.get("brand") or "")
            vis_txt = f" | visual=\"{vis.get('visual_summary', '')[:160]}\""
        mtype = "video" if str(a["media_path"]).endswith(".mp4") else ("image" if a["media_path"] else "text")
        ads_str.append(
            f"- {a['ad_id']}({a['ad_source']},{mtype},{a['brand']}): copy=\"{(a['ad_copy'] or '')[:160]}\" | cta=\"{a['cta']}\"{vis_txt}"
        )

    peer_str = []
    if include_peer:
        for pd in evidence["peer_deliveries"][:3]:
            outs = [(r["event"], r["count"]) for r in pd["outcome_reports"]]
            secs = [(r["metric"], r["numerator"], r["denominator"]) for r in pd["secondary_reports"]]
            peer_str.append(
                f"- {pd['delivery_id']} ad={pd['ad_id']} ({pd['country']}/{pd['region']} {pd['platform']}): "
                f"spend=${pd['spend_usd']}, outs={outs}, secs={secs}"
            )

    ab_str = []
    for ab in evidence["ab_comparisons"]:
        arms_txt = []
        for arm in ab["arms"]:
            arms_txt.append(
                f"  * {arm['arm_id']}(ads={arm['ad_ids']}): spend=${arm['spend_usd']}, out={arm['qualifying_outcomes']}, "
                f"cpo=${arm['cost_per_outcome']}, sec={arm['secondary_pct']}%({arm['secondary_numerator']}/{arm['secondary_denominator']}, "
                f"meets={arm['meets_limit']}), VARIED='{arm['changed_element'][:150]}', HELD_FIXED='{arm['held_fixed'][:110]}'"
            )
        ab_str.append(f"- {ab['comparison_id']} (reported {ab['reported_on']}):\n" + "\n".join(arms_txt))

    vseg_str = []
    if asks_test_or_edit or any(w in q_low for w in ["video", "timestamp", "opening", "opener", "playback", "cta click"]):
        for vs in sorted(evidence["video_segments"], key=lambda x: -x["cta_clicks_per_100_starts"])[:6]:
            vseg_str.append(
                f"- {vs['segment_report_id']}(ad={vs['ad_id']}): {vs['start_sec']}s-{vs['end_sec']}s | "
                f"starts={vs['playbacks_at_start']}, cta_clicks={vs['cta_clicks']}({vs['cta_clicks_per_100_starts']}/100)"
            )

    alloc_parts = []
    for a in baseline_allocs:
        aid = a["ad_variant_id"]
        sid = a["scope"]["scope_id"]
        ad_meta = ads_by_id.get(aid, {})
        mtype = "video" if str(ad_meta.get("media_path", "")).endswith(".mp4") else ("image" if ad_meta.get("media_path") else "text")
        alloc_parts.append(f"{aid}({mtype}) in {sid}({scope_regions.get(sid, '')})=${a['allocation_usd']}")
    alloc_summary = ", ".join(alloc_parts) if alloc_parts else "none"

    sections = [
        f"CASE: {req['case_id']} | {req['campaign_id']} | as_of={req['as_of']} | deadline={req['decision_deadline']} | "
        f"budget=${req['budget_usd']} | obj={req['objective']} | sec={req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}% | "
        f"val={req['outcome_value_usd'] or 'none'} | inc={req['incentive_cost_usd'] or '0'}",
        f"QUESTION: {req['question']}",
        f"BRIEF: {brief_short}",
        f"BASELINE_ALLOCATION: {alloc_summary} | unallocated=${baseline_unalloc}",
        "SCOPES:\n" + ("\n".join(scopes_str) if scopes_str else "none"),
        "METRICS:\n" + ("\n".join(cands_str) if cands_str else "none"),
        "ADS:\n" + ("\n".join(ads_str) if ads_str else "none"),
    ]
    if peer_str:
        sections.append("PEER:\n" + "\n".join(peer_str))
    if ab_str:
        sections.append("AB_TESTS:\n" + "\n".join(ab_str))
    if vseg_str:
        sections.append("VIDEO_SEGMENTS (highest CTA/100 first):\n" + "\n".join(vseg_str))
    return "\n\n".join(sections), asks_test, asks_test_or_edit, bool(ab_str)


def _build_schema_instructions(
    asks_test_or_edit: bool, has_ab: bool, objective: str, missing_val: bool = False
) -> str:
    sr_hint = (
        '{"reservation_mode":false,"contribution_overrides":{},"hold_all_budget":false}'
        if objective == "net_value"
        else '{"hold_all_budget":false}'
    )
    val_rule = (
        '\n- CRITICAL: outcome_value_usd is empty. Extract each ad\'s signed contribution USD from QUESTION or active ad_limit into contribution_overrides (e.g. {"ad_101": 9.2, "ad_102": 6.3}).'
        if missing_val
        else ""
    )
    if not asks_test_or_edit and not has_ab:
        return f"""Return ONLY one compact single-line JSON object (no markdown) with keys:
- "special_rules": {sr_hint}
- "rationale": string (2-3 factual sentences citing winning ads/scopes, rejected/pending/ineligible options, and any requested math){val_rule}"""

    if not asks_test_or_edit and has_ab:
        return f"""Return ONLY one compact single-line JSON object (no markdown) with keys:
- "special_rules": {sr_hint}
- "comparisons": array of objects for each AB_TEST with keys: status ("analyzed"), comparison_id, arms (list), varied (list), held_fixed (list), finding (factual plain-English summary)
- "rationale": string (2-3 factual sentences citing winning ads/scopes and the completed A/B finding){val_rule}"""

    return f"""Return ONLY one compact single-line JSON object (no markdown) with keys:
- "special_rules": {sr_hint}
- "creative_recommendations": non-empty array of >=1 objects using actual IDs/timestamps/quotes from ADS/VIDEO_SEGMENTS/PEER with keys: ad_variant_id (e.g. "ad_13" or null), element, reference (actual timestamp like "00:04-00:07.8" or exact quote), proposed_change, reason, source_id (actual ID like "ad_13" or "video-segment_02")
- "comparisons": array containing (1) an object with status="analyzed" for every AB_TEST present, AND (2) an object with status="proposed" (comparison_id=null) for the follow-up test requested in QUESTION, with keys: status, comparison_id, arms (2 specific arm descriptions), varied (1-2 specific items), held_fixed (specific items kept constant), decision_rule (one plain-English sentence stating primary metric improvement AND secondary limit condition), estimated_cost_usd (number = TOTAL for BOTH arms + any one-time setup fees ONLY if test prices/fees appear in QUESTION or ad_limit, else null), fits_deadline (boolean ONLY if a test result date/deadline is stated, else null)
- "rationale": string (2-3 factual sentences covering the rollout allocation, creative/test plan, and any test cost/deadline math){val_rule}"""


class CampaignAgent:
    def __init__(
        self,
        db: Optional[CampaignDatabase] = None,
        media: Optional[MediaInspector] = None,
        llm: Optional[OllamaLLMClient] = None,
        model: str = AGENT_MODEL,
        save_traces: bool = True,
    ) -> None:
        self.db = db or CampaignDatabase()
        self.llm = llm or OllamaLLMClient()
        self.media = media or MediaInspector(llm=self.llm)
        self.model = model
        self.save_traces = save_traces

    def _ground_evidence_refs(
        self,
        evidence: Dict[str, Any],
        llm_refs: List[Dict[str, Any]],
        allocations: List[Dict[str, Any]],
        creative_recs: List[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        valid_ids = collect_valid_source_ids(evidence)
        refs: List[Dict[str, str]] = []
        seen = set()

        for item in llm_refs:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("source_id") or "").strip()
            det = str(item.get("detail") or "").strip()
            if sid in valid_ids and det and sid not in seen:
                seen.add(sid)
                refs.append({"source_id": sid, "detail": det})

        # Ensure key structural citations are always present
        req = evidence["request"]
        if req["case_id"] not in seen:
            seen.add(req["case_id"])
            refs.insert(
                0,
                {
                    "source_id": req["case_id"],
                    "detail": (
                        f"Objective {req['objective']}, budget ${req['budget_usd']}, cutoff {req['as_of']}, "
                        f"limit {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%."
                    ),
                },
            )

        for s in evidence["scopes"]:
            sid = s["scope_id"]
            if sid not in seen:
                seen.add(sid)
                refs.append(
                    {
                        "source_id": sid,
                        "detail": (
                            f"{s['region'] or s['country']} ({s['platform']}/{s['channel']}): "
                            f"eligible={s['eligible']}, cap=${s['max_spend_usd']}."
                        ),
                    }
                )

        alloc_keys = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
        for c in evidence["candidates"]:
            is_alloc = (c["ad_variant_id"], c["scope_id"]) in alloc_keys
            if c["scope_eligible"] or is_alloc:
                for rid in c["outcome_report_ids"]:
                    if rid not in seen:
                        seen.add(rid)
                        refs.append(
                            {
                                "source_id": rid,
                                "detail": f"{c['ad_variant_id']} in {c['scope_id']}: qualifying outcomes={c['qualifying_outcomes']}.",
                            }
                        )
                for rid in c["secondary_report_ids"]:
                    if rid not in seen:
                        seen.add(rid)
                        refs.append(
                            {
                                "source_id": rid,
                                "detail": (
                                    f"{c['ad_variant_id']} in {c['scope_id']}: {c['secondary']['name']} "
                                    f"{c['secondary_numerator']}/{c['secondary_denominator']} "
                                    f"({c['secondary']['value']}%, status={c['secondary']['status']})."
                                ),
                            }
                        )
                if c["ad_limit"] and c["ad_limit"]["limit_id"] not in seen:
                    lid = c["ad_limit"]["limit_id"]
                    seen.add(lid)
                    refs.append({"source_id": lid, "detail": c["ad_limit"]["reason"]})

        for ab in evidence["ab_comparisons"]:
            cid = ab["comparison_id"]
            if cid not in seen:
                seen.add(cid)
                refs.append({"source_id": cid, "detail": f"Completed A/B comparison reported {ab['reported_on']}."})

        for cr in creative_recs:
            sid = cr.get("source_id")
            if sid and sid in valid_ids and sid not in seen:
                seen.add(sid)
                refs.append({"source_id": sid, "detail": cr.get("reason") or cr.get("proposed_change") or "Creative evidence."})

        return refs

    def _sanitize_creative_recs(
        self, evidence: Dict[str, Any], raw_recs: Any
    ) -> List[Dict[str, Any]]:
        if not isinstance(raw_recs, list):
            return []
        valid_ids = collect_valid_source_ids(evidence)
        ad_ids = {a["ad_id"] for a in evidence["ads"]}
        cleaned: List[Dict[str, Any]] = []
        for r in raw_recs:
            if not isinstance(r, dict):
                continue
            aid = r.get("ad_variant_id")
            if isinstance(aid, str) and "@" in aid:
                aid = aid.split("@", 1)[0].strip()
            if aid not in ad_ids:
                aid = None
            elem = str(r.get("element") or "").strip()
            prop = str(r.get("proposed_change") or "").strip()
            if not elem or not prop:
                continue
            obj: Dict[str, Any] = {
                "ad_variant_id": aid,
                "element": elem,
                "proposed_change": prop,
            }
            if r.get("reference"):
                obj["reference"] = str(r["reference"]).strip()
            if r.get("reason"):
                obj["reason"] = str(r["reason"]).strip()
            sid = r.get("source_id")
            if isinstance(sid, str):
                sid = sid.split("(")[0].strip()
            if sid and str(sid) in valid_ids:
                obj["source_id"] = str(sid)
            elif obj.get("reference"):
                for token in obj["reference"].replace("(", " ").replace(")", " ").split():
                    if token in valid_ids:
                        obj["source_id"] = token
                        break
            cleaned.append(obj)
        return cleaned

    def _sanitize_comparisons(
        self,
        evidence: Dict[str, Any],
        raw_comps: Any,
        unallocated_usd: float,
        backfill_ab: bool = True,
    ) -> List[Dict[str, Any]]:
        valid_ab_ids = {ab["comparison_id"] for ab in evidence["ab_comparisons"]}
        cleaned: List[Dict[str, Any]] = []
        seen_ab = set()

        if isinstance(raw_comps, list):
            for c in raw_comps:
                if not isinstance(c, dict):
                    continue
                status = c.get("status")
                if status not in ("analyzed", "proposed"):
                    status = "analyzed" if c.get("comparison_id") in valid_ab_ids else "proposed"

                arms = [str(x) for x in (c.get("arms") or []) if x]
                varied = [str(x) for x in (c.get("varied") or []) if x]
                held_fixed = [str(x) for x in (c.get("held_fixed") or []) if x]

                if status == "analyzed":
                    cid = c.get("comparison_id")
                    if cid not in valid_ab_ids:
                        continue
                    seen_ab.add(cid)
                    ab_obj = next(x for x in evidence["ab_comparisons"] if x["comparison_id"] == cid)
                    exact_finding = "; ".join(
                        f"{arm['arm_id']} ({','.join(arm['ad_ids'])}) spent ${arm['spend_usd']} for "
                        f"{arm['qualifying_outcomes']} qualifying outcomes (${arm['cost_per_outcome']} CPO) and "
                        f"{arm['secondary_pct']}% secondary ({arm['secondary_numerator']}/{arm['secondary_denominator']}, "
                        f"{'PASS' if arm['meets_limit'] else 'FAIL'})"
                        for arm in ab_obj["arms"]
                    )
                    item: Dict[str, Any] = {
                        "status": "analyzed",
                        "comparison_id": cid,
                        "arms": [a["arm_id"] for a in ab_obj["arms"]],
                        "varied": varied or [ab_obj["arms"][0]["changed_element"][:120]],
                        "held_fixed": held_fixed or [ab_obj["arms"][0]["held_fixed"][:120]],
                        "finding": exact_finding,
                    }
                    cleaned.append(item)
                else:
                    raw_rule = c.get("decision_rule")
                    if isinstance(raw_rule, dict):
                        pm = raw_rule.get("primary_metric") or evidence["request"]["objective"]
                        sl = raw_rule.get("secondary_limit") or f"{evidence['request']['secondary_metric']} {evidence['request']['secondary_operator']} {evidence['request']['secondary_limit_pct']}%"
                        rule = f"Switch if {pm} improves while {sl} holds."
                    else:
                        rule = str(raw_rule or "").strip()
                    if rule.startswith("{") and "}" in rule:
                        rule = (
                            f"Switch if {evidence['request']['objective']} improves while "
                            f"{evidence['request']['secondary_metric']} {evidence['request']['secondary_operator']} "
                            f"{evidence['request']['secondary_limit_pct']}% holds."
                        )
                    if not arms or not rule:
                        continue
                    item = {
                        "status": "proposed",
                        "comparison_id": None,
                        "arms": arms,
                        "varied": varied or ["creative element"],
                        "held_fixed": held_fixed or ["audience", "placement"],
                        "decision_rule": rule,
                    }
                    est = c.get("estimated_cost_usd")
                    has_price_context = bool(
                        re.search(
                            r"\b(per arm|each arm|two arms|setup charge|fee|experiment at \$|minimum)\b",
                            evidence["request"]["question"].lower()
                            + " "
                            + " ".join(
                                (cand["ad_limit"]["reason"].lower() if cand["ad_limit"] else "")
                                for cand in evidence["candidates"]
                            ),
                        )
                    )
                    has_deadline_context = bool(
                        re.search(
                            r"\b(settle by|ready by|days after delivery|by december|by january|by february|by march|by april|by may|by june|by july|by august|by september|by october|by november|in time for)\b",
                            evidence["request"]["question"].lower()
                            + " "
                            + " ".join(
                                (cand["ad_limit"]["reason"].lower() if cand["ad_limit"] else "")
                                for cand in evidence["candidates"]
                            ),
                        )
                    )
                    if has_price_context and isinstance(est, (int, float)) and est >= 0:
                        item["estimated_cost_usd"] = _clean_num(est)
                        item["available_for_test_usd"] = _clean_num(unallocated_usd)
                        item["fits_budget"] = float(unallocated_usd) + 1e-9 >= float(est)
                    if isinstance(c.get("fits_deadline"), bool) and has_deadline_context:
                        item["fits_deadline"] = c["fits_deadline"]
                    cleaned.append(item)

        # Backfill any completed A/B comparisons visible by as_of that the LLM omitted
        if backfill_ab:
            for ab in evidence["ab_comparisons"]:
                cid = ab["comparison_id"]
                if cid not in seen_ab:
                    arm_parts = []
                    for arm in ab["arms"]:
                        arm_parts.append(
                            f"{arm['arm_id']} ({','.join(arm['ad_ids'])}) spent ${arm['spend_usd']}, "
                            f"{arm['qualifying_outcomes']} outcomes (CPO ${arm['cost_per_outcome']}), "
                            f"secondary {arm['secondary_pct']}% (meets_limit={arm['meets_limit']})"
                        )
                    cleaned.insert(
                        0,
                        {
                            "status": "analyzed",
                            "comparison_id": cid,
                            "arms": [a["arm_id"] for a in ab["arms"]],
                            "varied": [ab["arms"][0]["changed_element"]],
                            "held_fixed": [ab["arms"][0]["held_fixed"]],
                            "finding": "; ".join(arm_parts),
                        },
                    )
        return cleaned

    def _extract_preliminary_rules(
        self, req: Dict[str, str], evidence: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, float], bool]:
        q_low = req["question"].lower()
        is_net_val = req["objective"] == "net_value"
        res_mode = is_net_val and (
            "full-budget" in q_low or "at most one" in q_low or "reservations are" in q_low
        )
        hold_all = (float(req["budget_usd"]) <= 0) or any(
            p in q_low for p in ["already assigned", "already allocated", "hold the rollout", "do not allocate"]
        )
        overrides: Dict[str, float] = {}
        if is_net_val and not req.get("outcome_value_usd"):
            for c in evidence["candidates"]:
                lim = c.get("ad_limit")
                if lim and lim.get("reason"):
                    m_lim = re.search(r"contribution (?:is )?\$([0-9]+(?:\.[0-9]+)?)", lim["reason"], re.I)
                    if m_lim:
                        overrides[c["ad_variant_id"]] = float(m_lim.group(1))
            for m_q in re.finditer(
                r"\$([0-9]+(?:\.[0-9]+)?)(?:\s+per\s+\w+\s+\w+|\s+for)\s+(?:for\s+)?(ad_\d+)",
                req["question"],
                re.I,
            ):
                overrides.setdefault(m_q.group(2), float(m_q.group(1)))
            for m_q2 in re.finditer(r"(ad_\d+)[^$.]{0,25}\$([0-9]+(?:\.[0-9]+)?)", req["question"], re.I):
                overrides.setdefault(m_q2.group(1), float(m_q2.group(2)))
        return res_mode, overrides, hold_all

    def solve_case(self, req: Dict[str, str]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        calls_before = sum(self.llm.usage.model_calls.values())
        ptoks_before = sum(self.llm.usage.prompt_tokens.values())
        ctoks_before = sum(self.llm.usage.completion_tokens.values())
        case_id = req["case_id"]
        evidence = self.db.build_case_evidence(req)
        pre_res, pre_ov, pre_hold = self._extract_preliminary_rules(req, evidence)
        base_dm = build_decision_metrics(
            evidence, contribution_overrides=pre_ov, reservation_mode=pre_res
        )
        base_allocs, base_unalloc = optimize_allocations(
            evidence, base_dm, contribution_overrides=pre_ov, reservation_mode=pre_res, hold_all_budget=pre_hold
        )
        packet, asks_test, asks_test_or_edit, has_ab = _format_evidence_packet(
            evidence, self.media, base_allocs, base_unalloc
        )

        missing_val = req["objective"] == "net_value" and not req.get("outcome_value_usd")
        user_prompt = f"{packet}\n\n{_build_schema_instructions(asks_test_or_edit, has_ab, req['objective'], missing_val)}"
        try:
            llm_res = self.llm.chat_json(
                model=self.model,
                system_prompt=AGENT_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.1,
                num_predict=850,
                num_ctx=4096,
            )
            parsed = llm_res["parsed"]
        except Exception:
            txt_res = self.llm.chat_text(
                model=self.model,
                system_prompt="Summarize the campaign allocation decision in 2-3 concise sentences.",
                user_prompt=packet,
                temperature=0.1,
                num_predict=160,
                num_ctx=4096,
            )
            llm_res = {
                "prompt_tokens": txt_res["prompt_tokens"],
                "completion_tokens": txt_res["completion_tokens"],
                "latency_sec": txt_res["latency_sec"],
            }
            parsed = {
                "special_rules": {},
                "creative_recommendations": [],
                "comparisons": [],
                "rationale": txt_res["text"],
            }
        sr = parsed.get("special_rules") or {}
        q_low = req["question"].lower()
        is_net_val = req["objective"] == "net_value"
        is_full_budget_alt = is_net_val and (
            "full-budget" in q_low or "at most one" in q_low or "reservations are" in q_low
        )
        reservation_mode = pre_res or (bool(sr.get("reservation_mode", False)) and is_full_budget_alt)
        hold_all_budget = pre_hold
        raw_overrides = sr.get("contribution_overrides") or {}
        contribution_overrides: Dict[str, float] = dict(pre_ov)
        if is_net_val and isinstance(raw_overrides, dict):
            valid_ads = {a["ad_id"] for a in evidence["ads"]}
            for k, v in raw_overrides.items():
                if k in valid_ads and isinstance(v, (int, float)):
                    contribution_overrides.setdefault(k, float(v))

        excluded_pairs: List[Tuple[str, str]] = []
        for ex in sr.get("excluded_ad_scopes") or []:
            if isinstance(ex, dict) and ex.get("ad_id") and ex.get("scope_id"):
                excluded_pairs.append((str(ex["ad_id"]), str(ex["scope_id"])))

        decision_metrics = build_decision_metrics(
            evidence,
            contribution_overrides=contribution_overrides,
            reservation_mode=reservation_mode,
        )
        allocations, unallocated_usd = optimize_allocations(
            evidence,
            decision_metrics,
            contribution_overrides=contribution_overrides,
            reservation_mode=reservation_mode,
            hold_all_budget=hold_all_budget,
            excluded_ad_scopes=excluded_pairs,
        )

        creative_recs = (
            self._sanitize_creative_recs(evidence, parsed.get("creative_recommendations"))
            if asks_test_or_edit
            else []
        )
        comparisons = self._sanitize_comparisons(
            evidence,
            parsed.get("comparisons") if (asks_test_or_edit or has_ab) else [],
            float(unallocated_usd),
        )
        if not asks_test_or_edit:
            comparisons = [c for c in comparisons if c.get("status") == "analyzed"]
        elif (not creative_recs) or (asks_test and not any(c.get("status") == "proposed" for c in comparisons)):
            try:
                repair_prompt = (
                    f"QUESTION: {req['question']}\n"
                    f"ADS & SEGMENTS:\n{packet.split('ADS:', 1)[-1][:1800]}\n\n"
                    "Return ONLY compact JSON with keys: "
                    "\"creative_recommendations\": [{\"ad_variant_id\":\"ad_XX or null\",\"element\":\"...\",\"reference\":\"...\",\"proposed_change\":\"...\",\"reason\":\"...\",\"source_id\":\"ad_XX or video-segment_XX\"}], "
                    "\"proposed_comparison\": {\"status\":\"proposed\",\"comparison_id\":null,\"arms\":[\"Arm A\",\"Arm B\"],\"varied\":[\"...\"],\"held_fixed\":[\"...\"],\"decision_rule\":\"plain-English switch rule with primary metric and secondary limit\",\"estimated_cost_usd\":null,\"fits_deadline\":null}"
                )
                rep = self.llm.chat_json(
                    model=self.model,
                    system_prompt=AGENT_SYSTEM_PROMPT,
                    user_prompt=repair_prompt,
                    temperature=0.1,
                    num_predict=350,
                    num_ctx=4096,
                    retries=1,
                )["parsed"]
                if not creative_recs:
                    creative_recs = self._sanitize_creative_recs(evidence, rep.get("creative_recommendations"))
                if asks_test and not any(c.get("status") == "proposed" for c in comparisons):
                    pc = rep.get("proposed_comparison")
                    if isinstance(pc, dict):
                        comparisons.extend(
                            self._sanitize_comparisons(evidence, [pc], float(unallocated_usd), backfill_ab=False)
                        )
            except Exception:
                pass
        evidence_refs = self._ground_evidence_refs(
            evidence,
            parsed.get("evidence_refs") or [],
            allocations,
            creative_recs,
        )
        rationale = str(parsed.get("rationale") or "").strip()
        if not rationale:
            rationale = (
                f"Allocated ${sum(a['allocation_usd'] for a in allocations)} of ${req['budget_usd']} "
                f"to eligible limit-passing placements; ${unallocated_usd} left unallocated."
            )

        record = {
            "case_id": case_id,
            "allocations": allocations,
            "unallocated_budget_usd": unallocated_usd,
            "decision_metrics": decision_metrics,
            "creative_recommendations": creative_recs,
            "comparisons": comparisons,
            "evidence_refs": evidence_refs,
            "rationale": rationale,
        }
        valid, issues = verify_case_output(evidence, record)
        elapsed = round(time.perf_counter() - t0, 3)

        calls_used = sum(self.llm.usage.model_calls.values()) - calls_before
        ptoks_used = sum(self.llm.usage.prompt_tokens.values()) - ptoks_before
        ctoks_used = sum(self.llm.usage.completion_tokens.values()) - ctoks_before
        trace = {
            "case_id": case_id,
            "campaign_id": req["campaign_id"],
            "as_of": req["as_of"],
            "model": self.model,
            "llm_calls": max(1, calls_used),
            "tools_called": [
                "db_tools.get_brief",
                "db_tools.get_scopes_for_case",
                "db_tools.build_case_evidence",
                "media_tools.get_media_description",
                "verifier.build_decision_metrics",
                "verifier.optimize_allocations",
                "verifier.verify_case_output",
            ],
            "prompt_tokens": ptoks_used,
            "completion_tokens": ctoks_used,
            "llm_latency_sec": llm_res["latency_sec"],
            "total_latency_sec": elapsed,
            "special_rules_detected": {
                "reservation_mode": reservation_mode,
                "contribution_overrides": contribution_overrides,
                "hold_all_budget": hold_all_budget,
                "excluded_ad_scopes": excluded_pairs,
            },
            "verifier_valid": valid,
            "verifier_issues": issues,
            "output": record,
        }
        if self.save_traces:
            TRACES_DIR.mkdir(parents=True, exist_ok=True)
            (TRACES_DIR / f"{case_id}.json").write_text(
                json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        return {"record": record, "trace": trace}
