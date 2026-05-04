from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)

# India has no DST; safe fallback when `tzdata` is not installed (common on Windows).
_IST_FIXED = timezone(timedelta(hours=5, minutes=30))

_TZ_ALIASES: dict[str, str] = {
    "IST": "Asia/Kolkata",
    "INDIA": "Asia/Kolkata",
    "GMT": "UTC",
    "UTC+0": "UTC",
}


def resolve_timezone(name: str) -> str:
    """Map aliases / validate IANA id."""
    raw = name.strip()
    if not raw:
        raise ValueError("Empty timezone")
    canonical = _TZ_ALIASES.get(raw.upper(), raw)
    if canonical.upper() == "UTC":
        return "UTC"
    # IST rollup works without tzdata (fixed offset at runtime).
    if canonical == "Asia/Kolkata":
        return "Asia/Kolkata"
    try:
        ZoneInfo(canonical)
    except ZoneInfoNotFoundError as e:
        raise ValueError(
            f"Unknown or unavailable timezone {raw!r}. "
            "Install `tzdata` in your venv: pip install tzdata (required on Windows for most IANA zones).",
        ) from e
    return canonical


def _tzinfo(iana: str):
    """Resolve tzinfo; UTC and Asia/Kolkata work without the tzdata package."""
    if iana.upper() == "UTC":
        return timezone.utc
    if iana == "Asia/Kolkata":
        try:
            return ZoneInfo("Asia/Kolkata")
        except ZoneInfoNotFoundError:
            logger.warning(
                "tzdata not installed: using fixed UTC+05:30 for Asia/Kolkata. "
                "Run: pip install tzdata (recommended)."
            )
            return _IST_FIXED
    try:
        return ZoneInfo(iana)
    except ZoneInfoNotFoundError as e:
        raise ValueError(
            f"Timezone {iana!r} needs IANA data. Install: pip install tzdata",
        ) from e


def normalize_timezones(requested: list[str] | None) -> list[str]:
    """Return deduped IANA zones; default UTC + India Standard Time."""
    if not requested:
        return ["UTC", "Asia/Kolkata"]
    seen: set[str] = set()
    out: list[str] = []
    for item in requested:
        z = resolve_timezone(item)
        if z not in seen:
            seen.add(z)
            out.append(z)
    return out if out else ["UTC", "Asia/Kolkata"]


def _dt_utc(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def _iso(ms: int) -> str:
    return _dt_utc(ms).strftime("%Y-%m-%dT%H:%M:%SZ")


def _series_day_month(
    rows: list[dict[str, Any]],
    iana: str,
) -> tuple[
    dict[str, float],
    dict[str, int],
    dict[str, float],
    dict[str, int],
    float,
    float,
]:
    zi = _tzinfo(iana)
    now_z = datetime.now(zi)
    recent_start = now_z - timedelta(days=7)
    prior_start = now_z - timedelta(days=14)

    day_totals: dict[str, float] = defaultdict(float)
    day_counts: dict[str, int] = defaultdict(int)
    month_totals: dict[str, float] = defaultdict(float)
    month_counts: dict[str, int] = defaultdict(int)
    recent_total = 0.0
    prior_total = 0.0

    for r in rows:
        ms = int(r.get("received_at_ms") or 0)
        if ms <= 0:
            continue
        amt = float(r.get("amount") or 0)
        ts_z = _dt_utc(ms).astimezone(zi)
        dk = ts_z.strftime("%Y-%m-%d")
        mk = ts_z.strftime("%Y-%m")
        day_totals[dk] += amt
        day_counts[dk] += 1
        month_totals[mk] += amt
        month_counts[mk] += 1

        if ts_z >= recent_start:
            recent_total += amt
        elif prior_start <= ts_z < recent_start:
            prior_total += amt

    return (
        day_totals,
        day_counts,
        month_totals,
        month_counts,
        recent_total,
        prior_total,
    )


def _rollup_timezone(rows: list[dict[str, Any]], iana: str) -> dict[str, Any]:
    (
        day_totals,
        day_counts,
        month_totals,
        month_counts,
        recent_total,
        prior_total,
    ) = _series_day_month(rows, iana)

    spend_by_day = []
    for dkey in sorted(day_totals.keys()):
        c = day_counts[dkey]
        tot = day_totals[dkey]
        spend_by_day.append(
            {
                "day": dkey,
                "total": round(tot, 2),
                "count": c,
                "average_transaction_amount": round(tot / c, 2) if c else 0.0,
            },
        )

    spend_by_month = []
    for m in sorted(month_totals.keys()):
        c = month_counts[m]
        tot = month_totals[m]
        spend_by_month.append(
            {
                "month": m,
                "total": round(tot, 2),
                "count": c,
                "average_transaction_amount": round(tot / c, 2) if c else 0.0,
            },
        )

    pct_change = None
    if prior_total > 0:
        pct_change = round(((recent_total - prior_total) / prior_total) * 100.0, 1)

    seven_day_trend = {
        "recent_days_window": 7,
        "recent_total": round(recent_total, 2),
        "prior_window_total": round(prior_total, 2),
        "pct_change_vs_prior_window": pct_change,
        "anchor": iana,
    }

    return {
        "timezone": iana,
        "spend_by_day": spend_by_day,
        "spend_by_month": spend_by_month,
        "seven_day_trend": seven_day_trend,
        "_day_totals": day_totals,
        "_day_counts": day_counts,
        "_month_totals": month_totals,
        "_month_counts": month_counts,
    }


def _strip_internal_fields(rollup: dict[str, Any]) -> dict[str, Any]:
    return {
        "timezone": rollup["timezone"],
        "spend_by_day": rollup["spend_by_day"],
        "spend_by_month": rollup["spend_by_month"],
        "seven_day_trend": rollup["seven_day_trend"],
    }


def build_insights_payload(
    rows: list[dict[str, Any]],
    *,
    timezones: list[str] | None = None,
) -> dict[str, Any]:
    """Aggregates + per-timezone day/month rollups (IANA). Defaults: UTC, Asia/Kolkata."""
    zones = normalize_timezones(timezones)

    if not rows:
        roll_clean = [_strip_internal_fields(_rollup_timezone([], z)) for z in zones]
        utc_roll = _rollup_timezone([], "UTC")
        return {
            "summary": {
                "total_amount": 0.0,
                "transaction_count": 0,
                "average_transaction_amount": 0.0,
                "period_first_transaction_iso": None,
                "period_last_transaction_iso": None,
                "primary_currency": None,
            },
            "by_category": [],
            "by_status": [],
            "merchant_vs_p2p": {
                "merchant_spend": 0.0,
                "p2p_spend": 0.0,
                "merchant_transactions": 0,
                "p2p_transactions": 0,
            },
            "top_entities": [],
            "spend_by_day_utc": [],
            "spend_by_month_utc": [],
            "seven_day_trend": utc_roll["seven_day_trend"],
            "by_timezone": roll_clean,
            "highlights": ["No transactions logged yet."],
        }

    amounts = [float(r.get("amount") or 0) for r in rows]
    total_amount = round(sum(amounts), 2)
    n = len(rows)

    ts_sorted = sorted(int(r.get("received_at_ms") or 0) for r in rows if int(r.get("received_at_ms") or 0) > 0)
    period_first = _iso(ts_sorted[0]) if ts_sorted else None
    period_last = _iso(ts_sorted[-1]) if ts_sorted else None

    currencies = [str(r.get("currency") or "").strip().upper() for r in rows]
    primary_currency = max(set(currencies), key=currencies.count) if currencies else None

    cat_totals: dict[str, float] = defaultdict(float)
    cat_counts: dict[str, int] = defaultdict(int)
    status_totals: dict[str, float] = defaultdict(float)
    status_counts: dict[str, int] = defaultdict(int)
    entity_totals: dict[str, float] = defaultdict(float)
    entity_counts: dict[str, int] = defaultdict(int)

    merchant_spend = 0.0
    p2p_spend = 0.0
    merchant_tx = 0
    p2p_tx = 0

    for r in rows:
        amt = float(r.get("amount") or 0)
        cat_raw = str(r.get("category") or "").strip()
        category = cat_raw if cat_raw else "(uncategorized)"
        status = str(r.get("status") or "").strip() or "(unknown)"
        entity = str(r.get("entity_name") or "").strip() or "(unknown)"

        cat_totals[category] += amt
        cat_counts[category] += 1
        status_totals[status] += amt
        status_counts[status] += 1
        entity_totals[entity] += amt
        entity_counts[entity] += 1

        if bool(r.get("is_merchant")):
            merchant_spend += amt
            merchant_tx += 1
        else:
            p2p_spend += amt
            p2p_tx += 1

    by_category = []
    for cat, tot in sorted(cat_totals.items(), key=lambda x: -x[1]):
        pct = round((tot / total_amount) * 100.0, 1) if total_amount > 0 else 0.0
        by_category.append(
            {
                "category": cat,
                "total": round(tot, 2),
                "count": cat_counts[cat],
                "pct_of_total": pct,
            },
        )

    by_status = [
        {"status": s, "total": round(status_totals[s], 2), "count": status_counts[s]}
        for s in sorted(status_totals.keys(), key=lambda x: -status_totals[x])
    ]

    top_entities = sorted(entity_totals.items(), key=lambda x: -x[1])[:10]
    top_entities_out = [
        {"entity_name": name, "total": round(tot, 2), "count": entity_counts[name]}
        for name, tot in top_entities
    ]

    rollups_full = [_rollup_timezone(rows, z) for z in zones]
    by_timezone = [_strip_internal_fields(r) for r in rollups_full]
    utc_full = _rollup_timezone(rows, "UTC")

    avg_tx = round(total_amount / n, 2) if n else 0.0

    highlights: list[str] = []
    top_cat_name = by_category[0]["category"] if by_category else None
    top_cat_pct = by_category[0]["pct_of_total"] if by_category else None
    if top_cat_name and top_cat_pct is not None:
        highlights.append(
            f"Largest share of spend: {top_cat_name} (~{top_cat_pct}% of total).",
        )
    highlights.append(f"Average debit size: {primary_currency or ''} {avg_tx}".strip())

    ar_cnt = status_counts.get("ACTION_REQUIRED", 0)
    if ar_cnt:
        highlights.append(
            f"{ar_cnt} P2P payment(s) still need a category (ACTION_REQUIRED).",
        )

    utc_trend = utc_full["seven_day_trend"]
    pct_change = utc_trend["pct_change_vs_prior_window"]
    if pct_change is not None:
        direction = "up" if pct_change > 0 else "down" if pct_change < 0 else "flat"
        highlights.append(
            f"Last 7 days vs prior 7 days (UTC): spend {direction} ~{abs(pct_change)}%.",
        )

    merchant_share = (
        round((merchant_spend / total_amount) * 100.0, 1) if total_amount > 0 else 0.0
    )
    highlights.append(
        f"Merchant payments ~{merchant_share}% of total spend by amount.",
    )

    cur_prefix = f"{primary_currency} " if primary_currency else ""

    def _busiest_day_label(rollup_full: dict[str, Any], label_short: str) -> None:
        dt_tot = rollup_full["_day_totals"]
        dt_cnt = rollup_full["_day_counts"]
        if not dt_tot:
            return
        busiest = max(dt_tot, key=lambda k: dt_tot[k])
        highlights.append(
            f"Busiest day ({label_short}): {busiest} — {cur_prefix}{round(dt_tot[busiest], 2)} "
            f"across {dt_cnt[busiest]} txn(s).",
        )

    def _busiest_month_label(rollup_full: dict[str, Any], label_short: str) -> None:
        mt_tot = rollup_full["_month_totals"]
        mt_cnt = rollup_full["_month_counts"]
        if not mt_tot:
            return
        busiest = max(mt_tot, key=lambda k: mt_tot[k])
        highlights.append(
            f"Busiest month ({label_short}): {busiest} — {cur_prefix}{round(mt_tot[busiest], 2)} "
            f"across {mt_cnt[busiest]} txn(s).",
        )

    _busiest_day_label(utc_full, "UTC")
    _busiest_month_label(utc_full, "UTC")

    ist_full = next((r for r in rollups_full if r["timezone"] == "Asia/Kolkata"), None)
    if ist_full is not None:
        _busiest_day_label(ist_full, "IST / Asia/Kolkata")
        _busiest_month_label(ist_full, "IST / Asia/Kolkata")

    # Optional: 7d trend for IST when India zone requested
    if ist_full is not None:
        tr = ist_full["seven_day_trend"]
        p = tr["pct_change_vs_prior_window"]
        if p is not None:
            direction = "up" if p > 0 else "down" if p < 0 else "flat"
            highlights.append(
                f"Last 7 days vs prior 7 days (Asia/Kolkata): spend {direction} ~{abs(p)}%.",
            )

    payload = {
        "summary": {
            "total_amount": total_amount,
            "transaction_count": n,
            "average_transaction_amount": avg_tx,
            "period_first_transaction_iso": period_first,
            "period_last_transaction_iso": period_last,
            "primary_currency": primary_currency or None,
        },
        "by_category": by_category,
        "by_status": by_status,
        "merchant_vs_p2p": {
            "merchant_spend": round(merchant_spend, 2),
            "p2p_spend": round(p2p_spend, 2),
            "merchant_transactions": merchant_tx,
            "p2p_transactions": p2p_tx,
        },
        "top_entities": top_entities_out,
        "spend_by_day_utc": utc_full["spend_by_day"],
        "spend_by_month_utc": utc_full["spend_by_month"],
        "seven_day_trend": utc_full["seven_day_trend"],
        "by_timezone": by_timezone,
        "highlights": highlights[:16],
    }

    logger.debug(
        "insights: rows=%s total=%s categories=%s tz=%s",
        n,
        total_amount,
        len(by_category),
        zones,
    )
    return payload
