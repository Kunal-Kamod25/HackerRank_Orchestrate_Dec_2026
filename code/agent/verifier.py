import math
from typing import Any, Dict, List, Optional, Tuple


def _clean_num(val: float) -> Any:
    if val is None:
        return None
    r = round(float(val), 2)
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r


def build_decision_metrics(
    evidence: Dict[str, Any],
    contribution_overrides: Optional[Dict[str, float]] = None,
    reservation_mode: bool = False,
) -> List[Dict[str, Any]]:
    """Build decision_metrics_json items for all eligible scopes in the case."""
    req = evidence["request"]
    objective = req["objective"]
    budget_usd = float(req["budget_usd"])
    base_val = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    incentive = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0
    overrides = contribution_overrides or {}

    metrics: List[Dict[str, Any]] = []
    for c in evidence["candidates"]:
        if not c["scope_eligible"]:
            continue

        aid = c["ad_variant_id"]
        primary = dict(c["primary"])
        q_out = c["qualifying_outcomes"]
        spend = float(c["spend_usd"])

        if objective == "net_value":
            unit_val = overrides.get(aid, base_val)
            if reservation_mode and unit_val is not None and q_out is not None and spend > 0:
                proj_out = math.floor(budget_usd * (q_out / spend))
                proj_net = round(proj_out * (unit_val - incentive) - budget_usd, 2)
                primary = {
                    "name": "net_value",
                    "unit": "USD",
                    "value": proj_net,
                    "status": "projected",
                    "projected_qualifying_outcomes": proj_out,
                    "unit_contribution_usd": round(unit_val - incentive, 2),
                }
            elif unit_val is not None and q_out is not None and primary["status"] == "confirmed":
                primary["value"] = round(q_out * (unit_val - incentive) - spend, 2)

        sec = dict(c["secondary"])
        if c["secondary_numerator"] is not None:
            sec["numerator"] = c["secondary_numerator"]
        if c["secondary_denominator"] is not None:
            sec["denominator"] = c["secondary_denominator"]

        metrics.append(
            {
                "ad_variant_id": aid,
                "scope": {"scope_id": c["scope_id"]},
                "spend_usd": _clean_num(spend),
                "qualifying_outcomes": q_out,
                "primary": primary,
                "secondary": sec,
            }
        )
    return metrics


def optimize_allocations(
    evidence: Dict[str, Any],
    decision_metrics: List[Dict[str, Any]],
    contribution_overrides: Optional[Dict[str, float]] = None,
    reservation_mode: bool = False,
    hold_all_budget: bool = False,
    excluded_ad_scopes: Optional[List[Tuple[str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], Any]:
    """Compute constraint-verified budget allocations respecting eligibility, caps, and secondary limits."""
    req = evidence["request"]
    budget_usd = float(req["budget_usd"])
    objective = req["objective"]
    if hold_all_budget or budget_usd <= 0:
        return [], _clean_num(budget_usd)

    excluded = set(excluded_ad_scopes or [])
    dm_map = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in decision_metrics}

    # Gather eligible candidates that pass secondary limits
    eligible_cands: List[Dict[str, Any]] = []
    scope_caps: Dict[str, float] = {}
    for c in evidence["candidates"]:
        if not c["scope_eligible"]:
            continue
        sid = c["scope_id"]
        aid = c["ad_variant_id"]
        if (aid, sid) in excluded:
            continue
        sc = c["scope"]["max_spend_usd"]
        if sc is not None:
            scope_caps[sid] = float(sc)
        else:
            scope_caps[sid] = budget_usd
        if scope_caps[sid] <= 0:
            continue

        ad_cap = float(c["ad_limit"]["max_spend_usd"]) if c["ad_limit"] and c["ad_limit"]["max_spend_usd"] is not None else budget_usd
        if ad_cap <= 0:
            continue

        m = dm_map.get((aid, sid))
        if not m:
            continue
        if m["secondary"]["meets_limit"] is not True:
            continue
        if not reservation_mode and m["primary"]["status"] != "confirmed":
            continue
        if m["primary"]["value"] is None:
            continue

        eligible_cands.append((c, m, ad_cap))

    if reservation_mode:
        # Full-budget mutually exclusive alternatives: pick single highest positive net_value
        best = None
        for c, m, ad_cap in eligible_cands:
            sid = c["scope_id"]
            if scope_caps.get(sid, 0.0) + 1e-9 < budget_usd or ad_cap + 1e-9 < budget_usd:
                continue
            val = float(m["primary"]["value"])
            if val > 0 and (best is None or val > best[0]):
                best = (val, c["ad_variant_id"], sid)
        if best is None:
            return [], _clean_num(budget_usd)
        allocs = [
            {
                "ad_variant_id": best[1],
                "scope": {"scope_id": best[2]},
                "allocation_usd": _clean_num(budget_usd),
            }
        ]
        return allocs, 0

    # Score candidates per dollar for greedy optimal allocation
    def _rank_key(item: Tuple[Dict[str, Any], Dict[str, Any], float]) -> float:
        c, m, _ = item
        spend = float(c["spend_usd"]) or 1.0
        pval = float(m["primary"]["value"])
        if objective == "cost_per_outcome":
            return -pval  # lower cost_per_outcome is better
        if objective == "max_confirmed_outcomes":
            return float(c["qualifying_outcomes"] or 0) / spend
        if objective == "net_value":
            return pval / spend  # net value per dollar of ad spend
        return 0.0

    # Group by scope or allocate globally best efficiency first
    ranked = sorted(eligible_cands, key=_rank_key, reverse=True)
    rem_budget = budget_usd
    rem_scope = dict(scope_caps)
    allocs: List[Dict[str, Any]] = []

    for c, m, ad_cap in ranked:
        if rem_budget <= 1e-9:
            break
        sid = c["scope_id"]
        aid = c["ad_variant_id"]
        # For net_value, don't fund negative-ROI ads
        if objective == "net_value" and float(m["primary"]["value"]) <= 0:
            continue
        avail_scope = rem_scope.get(sid, 0.0)
        amt = min(rem_budget, avail_scope, ad_cap)
        if amt > 1e-9:
            amt_clean = _clean_num(amt)
            allocs.append(
                {
                    "ad_variant_id": aid,
                    "scope": {"scope_id": sid},
                    "allocation_usd": amt_clean,
                }
            )
            rem_budget = round(rem_budget - float(amt_clean), 4)
            rem_scope[sid] = round(avail_scope - float(amt_clean), 4)

    unallocated = _clean_num(max(0.0, rem_budget))
    return allocs, unallocated


def collect_valid_source_ids(evidence: Dict[str, Any]) -> set:
    valid = {evidence["request"]["case_id"], evidence["request"]["campaign_id"]}
    for s in evidence["scopes"]:
        valid.add(s["scope_id"])
    for a in evidence["ads"]:
        valid.add(a["ad_id"])
    for c in evidence["candidates"]:
        for d in c["delivery_ids"]:
            valid.add(d)
        for r in c["outcome_report_ids"]:
            valid.add(r)
        for r in c["secondary_report_ids"]:
            valid.add(r)
        for fr in c["funnel_reports"]:
            valid.add(fr["report_id"])
        if c["ad_limit"]:
            valid.add(c["ad_limit"]["limit_id"])
            for pl in c["ad_limit"].get("prior_limits", []):
                valid.add(pl["limit_id"])
    for ab in evidence["ab_comparisons"]:
        valid.add(ab["comparison_id"])
    for vs in evidence["video_segments"]:
        valid.add(vs["segment_report_id"])
    for pd in evidence["peer_deliveries"]:
        valid.add(pd["delivery_id"])
        valid.add(pd["scope_id"])
        for r in pd["outcome_reports"]:
            valid.add(r["report_id"])
        for r in pd["secondary_reports"]:
            valid.add(r["report_id"])
    return valid


def verify_case_output(evidence: Dict[str, Any], row: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Verify all hard constraints on the generated CSV record."""
    issues: List[str] = []
    req = evidence["request"]
    budget = float(req["budget_usd"])

    allocs = row["allocations"]
    unalloc = float(row["unallocated_budget_usd"])
    total_alloc = sum(float(a["allocation_usd"]) for a in allocs)
    if abs((total_alloc + unalloc) - budget) > 0.05:
        issues.append(f"Budget mismatch: alloc={total_alloc} + unalloc={unalloc} != {budget}")

    scopes_by_id = {s["scope_id"]: s for s in evidence["scopes"]}
    cand_map = {(c["ad_variant_id"], c["scope_id"]): c for c in evidence["candidates"]}
    dm_map = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in row["decision_metrics"]}

    scope_totals: Dict[str, float] = {}
    for a in allocs:
        aid = a["ad_variant_id"]
        sid = a["scope"]["scope_id"]
        amt = float(a["allocation_usd"])
        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt
        sc = scopes_by_id.get(sid)
        if not sc or sc["eligible"] != 1:
            issues.append(f"Allocated to ineligible scope {sid}")
        c = cand_map.get((aid, sid))
        if not c:
            issues.append(f"Allocated unknown candidate ({aid}, {sid})")
        else:
            if c["ad_limit"] and c["ad_limit"]["max_spend_usd"] is not None:
                if amt > float(c["ad_limit"]["max_spend_usd"]) + 1e-6:
                    issues.append(f"Exceeded ad_limit for ({aid}, {sid})")
        m = dm_map.get((aid, sid))
        if not m or m["secondary"]["meets_limit"] is not True:
            issues.append(f"Allocated ({aid}, {sid}) without passing secondary limit")

    for sid, tot in scope_totals.items():
        sc = scopes_by_id.get(sid)
        if sc and sc["max_spend_usd"] is not None and tot > float(sc["max_spend_usd"]) + 1e-6:
            issues.append(f"Scope {sid} total {tot} exceeds max_spend_usd {sc['max_spend_usd']}")

    valid_ids = collect_valid_source_ids(evidence)
    for ref in row["evidence_refs"]:
        if ref.get("source_id") not in valid_ids:
            issues.append(f"Unknown source_id in evidence_refs: {ref.get('source_id')}")

    if not row.get("rationale"):
        issues.append("Empty rationale")

    return len(issues) == 0, issues
