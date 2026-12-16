import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.config import BRIEFS_DIR, DATASET_DIR


def _connect(db_name: str) -> sqlite3.Connection:
    conn = sqlite3.connect(DATASET_DIR / f"{db_name}.sqlite")
    conn.row_factory = sqlite3.Row
    return conn


def load_all_briefs() -> Dict[str, Dict[str, str]]:
    """Map campaign_id -> {filename, title, text} by parsing Campaign ID from each brief."""
    briefs: Dict[str, Dict[str, str]] = {}
    for md_path in sorted(BRIEFS_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        cid = ""
        for line in text.splitlines():
            if "Campaign ID" in line and "`" in line:
                parts = line.split("`")
                if len(parts) >= 2:
                    cid = parts[1].strip()
                    break
        if cid:
            briefs[cid] = {
                "brief_file": md_path.name,
                "campaign_id": cid,
                "content": text,
            }
    return briefs


def evaluate_secondary_limit(value_pct: Optional[float], operator: str, limit_pct: float) -> Optional[bool]:
    if value_pct is None:
        return None
    if operator == "<=":
        return value_pct <= limit_pct + 1e-9
    if operator == ">=":
        return value_pct >= limit_pct - 1e-9
    if operator == "<":
        return value_pct < limit_pct - 1e-9
    if operator == ">":
        return value_pct > limit_pct + 1e-9
    return None


class CampaignDatabase:
    """Clean query layer enforcing as_of cutoffs, eligibility, caps, and report resolution."""

    def __init__(self) -> None:
        self.briefs = load_all_briefs()
        self.conns = {
            name: _connect(name)
            for name in [
                "case_scopes",
                "ad_limits",
                "ads",
                "delivery_report",
                "outcome_reports",
                "secondary_reports",
                "ab_tests",
                "video_segment_metrics",
            ]
        }

    def close(self) -> None:
        for c in self.conns.values():
            c.close()

    def get_brief(self, campaign_id: str) -> Dict[str, str]:
        return self.briefs.get(campaign_id, {"brief_file": "", "campaign_id": campaign_id, "content": ""})

    def get_ads_for_campaign(self, campaign_id: str) -> List[Dict[str, Any]]:
        rows = self.conns["ads"].execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id",
            (campaign_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_scopes_for_case(self, case_id: str) -> List[Dict[str, Any]]:
        rows = self.conns["case_scopes"].execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def _latest_outcome_for_delivery(
        self, delivery_id: str, success_event: str, as_of: str
    ) -> Dict[str, Any]:
        rows = self.conns["outcome_reports"].execute(
            """
            SELECT * FROM outcome_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            (delivery_id, as_of),
        ).fetchall()
        latest_by_event: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            ev = r["event"]
            if ev not in latest_by_event:
                latest_by_event[ev] = dict(r)
        primary_row = latest_by_event.get(success_event)
        return {
            "primary_report": primary_row,
            "all_latest_reports": list(latest_by_event.values()),
        }

    def _latest_secondary_for_delivery(
        self, delivery_id: str, secondary_metric: str, as_of: str
    ) -> Optional[Dict[str, Any]]:
        row = self.conns["secondary_reports"].execute(
            """
            SELECT * FROM secondary_reports
            WHERE delivery_id = ? AND metric = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            LIMIT 1
            """,
            (delivery_id, secondary_metric, as_of),
        ).fetchone()
        return dict(row) if row else None

    def _active_ad_limits(self, scope_ids: List[str], as_of: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
        if not scope_ids:
            return {}
        ph = ",".join("?" * len(scope_ids))
        rows = self.conns["ad_limits"].execute(
            f"""
            SELECT * FROM ad_limits
            WHERE scope_id IN ({ph}) AND effective_on <= ? AND reported_on <= ?
            ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
            """,
            (*scope_ids, as_of, as_of),
        ).fetchall()
        active: Dict[Tuple[str, str], Dict[str, Any]] = {}
        history: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for r in rows:
            d = dict(r)
            key = (d["scope_id"], d["ad_id"])
            history.setdefault(key, []).append(d)
            if key not in active:
                active[key] = d
        for k, lim in active.items():
            lim["prior_limits"] = history[k][1:]
        return active

    def get_peer_deliveries(self, peer_ad_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not peer_ad_ids:
            return []
        ph = ",".join("?" * len(peer_ad_ids))
        rows = self.conns["delivery_report"].execute(
            f"""
            SELECT * FROM delivery_report
            WHERE ad_id IN ({ph}) AND delivery_date <= ?
            ORDER BY delivery_id
            """,
            (*peer_ad_ids, as_of),
        ).fetchall()
        sids = sorted({r["scope_id"] for r in rows})
        scope_map: Dict[str, Dict[str, Any]] = {}
        if sids:
            sph = ",".join("?" * len(sids))
            for sr in self.conns["case_scopes"].execute(
                f"SELECT * FROM case_scopes WHERE scope_id IN ({sph})", sids
            ).fetchall():
                scope_map[sr["scope_id"]] = dict(sr)
        results = []
        for r in rows:
            d = dict(r)
            sc = scope_map.get(d["scope_id"], {})
            for fld in ("country", "region", "audience", "platform", "channel", "language"):
                d[fld] = sc.get(fld)
            out_rows = [
                dict(x)
                for x in self.conns["outcome_reports"].execute(
                    "SELECT * FROM outcome_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on DESC",
                    (d["delivery_id"], as_of),
                ).fetchall()
            ]
            sec_rows = [
                dict(x)
                for x in self.conns["secondary_reports"].execute(
                    "SELECT * FROM secondary_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on DESC",
                    (d["delivery_id"], as_of),
                ).fetchall()
            ]
            d["outcome_reports"] = out_rows
            d["secondary_reports"] = sec_rows
            results.append(d)
        return results

    def build_case_evidence(self, req: Dict[str, str]) -> Dict[str, Any]:
        case_id = req["case_id"]
        campaign_id = req["campaign_id"]
        as_of = req["as_of"]
        budget_usd = float(req["budget_usd"])
        objective = req["objective"]
        success_event = req["success_event"]
        outcome_val = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
        incentive_cost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = float(req["secondary_limit_pct"])

        brief = self.get_brief(campaign_id)
        ads = self.get_ads_for_campaign(campaign_id)
        ads_by_id = {a["ad_id"]: a for a in ads}
        scopes = self.get_scopes_for_case(case_id)
        scopes_by_id = {s["scope_id"]: s for s in scopes}
        scope_ids = [s["scope_id"] for s in scopes]

        ad_limits_map = self._active_ad_limits(scope_ids, as_of)

        # Retrieve deliveries in all case scopes up to as_of
        deliveries: List[Dict[str, Any]] = []
        if scope_ids:
            ph = ",".join("?" * len(scope_ids))
            del_rows = self.conns["delivery_report"].execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({ph}) AND delivery_date <= ?
                ORDER BY delivery_id
                """,
                (*scope_ids, as_of),
            ).fetchall()
            deliveries = [dict(r) for r in del_rows]

        # Attach outcome, secondary, and video segments to each delivery
        del_ids = [d["delivery_id"] for d in deliveries]
        del_lookup = {d["delivery_id"]: d for d in deliveries}
        video_segments: List[Dict[str, Any]] = []
        ab_rows: List[Dict[str, Any]] = []
        if del_ids:
            dph = ",".join("?" * len(del_ids))
            video_segments = [
                dict(r)
                for r in self.conns["video_segment_metrics"].execute(
                    f"""
                    SELECT *
                    FROM video_segment_metrics
                    WHERE delivery_id IN ({dph}) AND reported_on <= ?
                    ORDER BY delivery_id, segment_start_ms
                    """,
                    (*del_ids, as_of),
                ).fetchall()
            ]
            for seg in video_segments:
                d_info = del_lookup.get(seg["delivery_id"], {})
                seg["ad_id"] = d_info.get("ad_id")
                seg["scope_id"] = d_info.get("scope_id")
                starts = seg["playbacks_at_start"] or 0
                clicks = seg["cta_clicks"] or 0
                seg["cta_clicks_per_100_starts"] = round(100.0 * clicks / starts, 2) if starts > 0 else 0.0
                seg["start_sec"] = round(seg["segment_start_ms"] / 1000.0, 2)
                seg["end_sec"] = round(seg["segment_end_ms"] / 1000.0, 2)

            ab_rows = [
                dict(r)
                for r in self.conns["ab_tests"].execute(
                    f"""
                    SELECT * FROM ab_tests
                    WHERE delivery_id IN ({dph}) AND reported_on <= ?
                    ORDER BY comparison_id, arm_id, delivery_id
                    """,
                    (*del_ids, as_of),
                ).fetchall()
            ]

        # Enrich individual deliveries
        enriched_deliveries: Dict[str, Dict[str, Any]] = {}
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for d in deliveries:
            did = d["delivery_id"]
            out_info = self._latest_outcome_for_delivery(did, success_event, as_of)
            sec_row = self._latest_secondary_for_delivery(did, sec_metric, as_of)
            d["primary_report"] = out_info["primary_report"]
            d["all_outcome_reports"] = out_info["all_latest_reports"]
            d["secondary_report"] = sec_row
            enriched_deliveries[did] = d
            grouped.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

        # Build pooled metrics per (ad_variant_id, scope_id) for all scopes (marking eligible vs ineligible)
        candidates: List[Dict[str, Any]] = []
        for (sid, aid), dlist in grouped.items():
            scope = scopes_by_id[sid]
            total_spend = round(sum(float(x["spend_usd"]) for x in dlist), 2)
            total_imp = sum(int(x["impressions"]) for x in dlist)
            total_clicks = sum(int(x["clicks"]) for x in dlist)

            # Pool primary outcomes
            p_reports = [x["primary_report"] for x in dlist]
            if any(r is None for r in p_reports):
                p_status = "unavailable"
                p_count: Optional[int] = None
                p_settles = None
            elif any(r["count"] is None for r in p_reports):
                p_status = "pending"
                p_count = None
                p_settles = max((r["settles_on"] for r in p_reports if r and r["settles_on"]), default=None)
            else:
                p_status = "confirmed"
                p_count = sum(int(r["count"]) for r in p_reports)
                p_settles = None

            # Compute primary metric value
            if objective == "cost_per_outcome":
                p_unit = "USD"
                if p_status == "confirmed" and p_count is not None and p_count > 0:
                    p_value: Optional[float] = round(total_spend / p_count, 2)
                elif p_status == "confirmed" and p_count == 0:
                    p_status = "unavailable"
                    p_value = None
                else:
                    p_value = None
            elif objective == "max_confirmed_outcomes":
                p_unit = "count"
                p_value = p_count if p_status == "confirmed" else None
            elif objective == "net_value":
                p_unit = "USD"
                if p_status == "confirmed" and p_count is not None and outcome_val is not None:
                    p_value = round(p_count * (outcome_val - incentive_cost) - total_spend, 2)
                else:
                    p_value = None
            else:
                p_unit = "USD"
                p_value = None

            # Pool secondary metric
            s_reports = [x["secondary_report"] for x in dlist]
            if any(r is None for r in s_reports):
                s_status = "unavailable"
                s_num, s_den = None, None
                s_val: Optional[float] = None
                s_settles = None
                s_meets = None
            elif any(r["numerator"] is None for r in s_reports):
                s_status = "pending"
                s_num = None
                s_den = sum(int(r["denominator"]) for r in s_reports if r["denominator"] is not None)
                s_val = None
                s_settles = max((r["settles_on"] for r in s_reports if r and r["settles_on"]), default=None)
                s_meets = None
            else:
                s_num = sum(int(r["numerator"]) for r in s_reports)
                s_den = sum(int(r["denominator"]) for r in s_reports)
                if s_den == 0:
                    s_status = "unavailable"
                    s_val = None
                    s_meets = None
                else:
                    s_status = "confirmed"
                    exact_pct = 100.0 * s_num / s_den
                    s_val = round(exact_pct, 2)
                    s_meets = evaluate_secondary_limit(exact_pct, sec_op, sec_limit)
                s_settles = None

            ad_lim = ad_limits_map.get((sid, aid))
            scope_cap = scope["max_spend_usd"]
            ad_cap = ad_lim["max_spend_usd"] if ad_lim else None
            effective_cap = None
            if scope["eligible"] == 1:
                caps = [c for c in (scope_cap, ad_cap, budget_usd) if c is not None]
                effective_cap = min(caps) if caps else budget_usd

            candidates.append(
                {
                    "ad_variant_id": aid,
                    "scope_id": sid,
                    "scope_eligible": scope["eligible"] == 1,
                    "scope": scope,
                    "delivery_ids": [x["delivery_id"] for x in dlist],
                    "spend_usd": total_spend,
                    "impressions": total_imp,
                    "clicks": total_clicks,
                    "qualifying_outcomes": p_count,
                    "primary": {
                        "name": objective,
                        "unit": p_unit,
                        "value": p_value,
                        "status": p_status,
                    },
                    "primary_settles_on": p_settles,
                    "secondary": {
                        "name": sec_metric,
                        "unit": "percent",
                        "value": s_val,
                        "status": s_status,
                        "limit": sec_limit,
                        "operator": sec_op,
                        "meets_limit": s_meets,
                    },
                    "secondary_numerator": s_num,
                    "secondary_denominator": s_den,
                    "secondary_settles_on": s_settles,
                    "ad_limit": ad_lim,
                    "effective_max_spend_usd": effective_cap,
                    "outcome_report_ids": [r["report_id"] for r in p_reports if r],
                    "secondary_report_ids": [r["report_id"] for r in s_reports if r],
                    "funnel_reports": [
                        {
                            "report_id": r["report_id"],
                            "event": r["event"],
                            "stage": r["stage"],
                            "count": r["count"],
                            "measurement_definition": r["measurement_definition"],
                        }
                        for x in dlist
                        for r in x["all_outcome_reports"]
                        if r["event"] != success_event or r["stage"] != "outcome"
                    ],
                }
            )

        # Build completed A/B comparisons visible by as_of
        ab_comparisons: List[Dict[str, Any]] = []
        comp_groups: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for row in ab_rows:
            comp_groups.setdefault(row["comparison_id"], {}).setdefault(row["arm_id"], []).append(row)
        for comp_id, arms_dict in comp_groups.items():
            arm_summaries = []
            for arm_id, arm_rows in sorted(arms_dict.items()):
                dids = [r["delivery_id"] for r in arm_rows]
                d_objs = [enriched_deliveries[did] for did in dids if did in enriched_deliveries]
                spend = round(sum(float(x["spend_usd"]) for x in d_objs), 2)
                ad_ids = sorted({x["ad_id"] for x in d_objs})
                p_reps = [x["primary_report"] for x in d_objs]
                s_reps = [x["secondary_report"] for x in d_objs]
                out_cnt = (
                    sum(int(r["count"]) for r in p_reps)
                    if p_reps and all(r and r["count"] is not None for r in p_reps)
                    else None
                )
                cpo = round(spend / out_cnt, 2) if out_cnt and out_cnt > 0 else None
                sec_num = (
                    sum(int(r["numerator"]) for r in s_reps)
                    if s_reps and all(r and r["numerator"] is not None for r in s_reps)
                    else None
                )
                sec_den = (
                    sum(int(r["denominator"]) for r in s_reps)
                    if s_reps and all(r and r["denominator"] is not None for r in s_reps)
                    else None
                )
                sec_pct = round(100.0 * sec_num / sec_den, 2) if sec_num is not None and sec_den else None
                sec_ok = evaluate_secondary_limit(
                    (100.0 * sec_num / sec_den) if sec_num is not None and sec_den else None,
                    sec_op,
                    sec_limit,
                )
                arm_summaries.append(
                    {
                        "arm_id": arm_id,
                        "delivery_ids": dids,
                        "ad_ids": ad_ids,
                        "spend_usd": spend,
                        "qualifying_outcomes": out_cnt,
                        "cost_per_outcome": cpo,
                        "secondary_numerator": sec_num,
                        "secondary_denominator": sec_den,
                        "secondary_pct": sec_pct,
                        "meets_limit": sec_ok,
                        "assignment_method": arm_rows[0]["assignment_method"],
                        "changed_element": arm_rows[0]["changed_element"],
                        "held_fixed": arm_rows[0]["held_fixed"],
                        "outcome_report_ids": [r["report_id"] for r in p_reps if r],
                        "secondary_report_ids": [r["report_id"] for r in s_reps if r],
                    }
                )
            ab_comparisons.append(
                {
                    "comparison_id": comp_id,
                    "reported_on": next(iter(arms_dict.values()))[0]["reported_on"],
                    "arms": arm_summaries,
                }
            )

        peer_ads = [a for a in ads if a["ad_source"] == "peer"]
        peer_deliveries = self.get_peer_deliveries([a["ad_id"] for a in peer_ads], as_of)

        return {
            "request": req,
            "brief": brief,
            "scopes": scopes,
            "ads": ads,
            "ads_by_id": ads_by_id,
            "candidates": candidates,
            "ab_comparisons": ab_comparisons,
            "video_segments": video_segments,
            "peer_ads": peer_ads,
            "peer_deliveries": peer_deliveries,
        }
