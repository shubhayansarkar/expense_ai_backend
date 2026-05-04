import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app import categorize, groq_parser, insights, storage
from app.config import Settings, get_settings
from app.redaction import redact_sms_body

logger = logging.getLogger(__name__)


def _raise_storage_permission(path: Path, exc: PermissionError) -> None:
    logger.exception("storage: permission denied writing %s", path)
    raise HTTPException(
        status_code=503,
        detail=(
            f"Cannot write {path}: another program may have this file open "
            "(often Excel with expenses.csv), or the folder is read-only. "
            "Close the file and retry."
        ),
    ) from exc


def _user_id_or_400(raw: str | None) -> str:
    try:
        return storage.sanitize_user_id(raw)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _configure_app_logging(settings: Settings) -> None:
    level = getattr(logging, settings.log_level.upper(), logging.DEBUG)
    pkg = logging.getLogger("app")
    pkg.setLevel(level)
    pkg.propagate = False
    if not pkg.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"),
        )
        pkg.addHandler(handler)


class ParseSmsRequest(BaseModel):
    senderAddress: str = Field(..., description="SMS sender id / gateway address")
    body: str
    receivedAtMillis: int
    api_key: str
    user_id: str = Field(
        default="default",
        description="Tenant id per device/account (letters, digits, ._-). Isolated CSV + entity map.",
    )


class ParseSmsResponse(BaseModel):
    status: Literal["SUCCESS", "ACTION_REQUIRED", "IGNORED"]
    amount: float
    category: str
    is_merchant: bool
    daily_total: float
    user_id: str


class RegisterEntityRequest(BaseModel):
    api_key: str
    entity_name: str
    category: str
    user_id: str = Field(
        default="default",
        description="Must match parse-sms user_id for this person’s mapping.",
    )


class RegisterEntityResponse(BaseModel):
    ok: bool
    user_id: str


class ExpenseRecord(BaseModel):
    model_config = {"extra": "ignore"}

    received_at_ms: int
    sender_address: str
    amount: float
    currency: str
    category: str
    entity_name: str
    is_merchant: bool
    status: str
    counts_toward_daily_total: bool


class ExpensesListResponse(BaseModel):
    """Full expense log derived from expenses.csv."""

    user_id: str
    file: str
    row_count: int
    expenses: list[ExpenseRecord]


class InsightSummary(BaseModel):
    total_amount: float
    transaction_count: int
    average_transaction_amount: float
    period_first_transaction_iso: str | None
    period_last_transaction_iso: str | None
    primary_currency: str | None


class CategoryBreakdown(BaseModel):
    category: str
    total: float
    count: int
    pct_of_total: float


class StatusBreakdown(BaseModel):
    status: str
    total: float
    count: int


class MerchantP2PSplit(BaseModel):
    merchant_spend: float
    p2p_spend: float
    merchant_transactions: int
    p2p_transactions: int


class EntityRank(BaseModel):
    entity_name: str
    total: float
    count: int


class DailySpend(BaseModel):
    """Per calendar day in the rollup timezone (`YYYY-MM-DD`)."""

    day: str
    total: float
    count: int
    average_transaction_amount: float


class MonthlySpend(BaseModel):
    month: str
    total: float
    count: int
    average_transaction_amount: float


class SevenDayTrend(BaseModel):
    recent_days_window: int
    recent_total: float
    prior_window_total: float
    pct_change_vs_prior_window: float | None
    anchor: str


class TimezoneRollup(BaseModel):
    """Day/month buckets and 7-day trend using local calendar boundaries for this zone."""

    timezone: str
    spend_by_day: list[DailySpend]
    spend_by_month: list[MonthlySpend]
    seven_day_trend: SevenDayTrend


class InsightsResponse(BaseModel):
    """Aggregates and lightweight textual highlights over expenses.csv."""

    user_id: str
    summary: InsightSummary
    by_category: list[CategoryBreakdown]
    by_status: list[StatusBreakdown]
    merchant_vs_p2p: MerchantP2PSplit
    top_entities: list[EntityRank]
    spend_by_day_utc: list[DailySpend]
    spend_by_month_utc: list[MonthlySpend]
    seven_day_trend: SevenDayTrend
    by_timezone: list[TimezoneRollup]
    highlights: list[str]


def _insights_timezone_params(
    tz: list[str] | None,
    timezones_csv: str | None,
) -> list[str] | None:
    parts: list[str] = []
    if tz:
        parts.extend(tz)
    if timezones_csv:
        parts.extend(p.strip() for p in timezones_csv.split(",") if p.strip())
    return parts if parts else None


def _verify_handshake(settings: Settings, api_key: str) -> None:
    if not settings.api_secret_handshake_key:
        raise HTTPException(
            status_code=503,
            detail="Server handshake key is not configured",
        )
    if api_key != settings.api_secret_handshake_key:
        raise HTTPException(status_code=401, detail="Invalid api_key")


def _float_amount(raw: object) -> float:
    if raw is None:
        return 0.0
    try:
        return round(float(raw), 2)
    except (TypeError, ValueError):
        return 0.0


def process_incoming_sms(settings: Settings, req: ParseSmsRequest) -> ParseSmsResponse:
    logger.info(
        "parse-sms: sender=%r receivedAtMillis=%s body_chars=%s",
        req.senderAddress,
        req.receivedAtMillis,
        len(req.body or ""),
    )
    _verify_handshake(settings, req.api_key)
    uid = _user_id_or_400(req.user_id)
    logger.info("parse-sms: user_id=%r", uid)
    logger.debug("parse-sms: handshake ok (api_key not logged)")
    redacted = redact_sms_body(req.body)
    llm = groq_parser.get_chat_groq(settings)
    try:
        extracted = groq_parser.parse_transaction_sms(
            llm=llm,
            redacted_body=redacted,
        )
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=502,
            detail="Model returned invalid JSON",
        ) from e
    except Exception as e:
        logger.exception("parse-sms: Groq / JSON failure")
        raise HTTPException(status_code=502, detail=f"Groq LLM error: {e}") from e

    logger.info("parse-sms: extracted=%s", json.dumps(extracted, ensure_ascii=False, default=str))

    intent = extracted.get("intent")
    direction = str(extracted.get("transaction_direction") or "").lower()
    amount = _float_amount(extracted.get("amount"))
    currency = str(extracted.get("currency") or "INR")
    entity_raw = extracted.get("entity_name")
    entity_name = entity_raw.strip() if isinstance(entity_raw, str) else ""
    source_raw = extracted.get("source_type")
    source_type = str(source_raw) if source_raw else ""

    ignored = ParseSmsResponse(
        status="IGNORED",
        amount=0.0,
        category="",
        is_merchant=False,
        daily_total=storage.daily_total_for_day(settings, uid, req.receivedAtMillis),
        user_id=uid,
    )

    if intent != "Financial_Transaction":
        logger.info("parse-sms: IGNORED reason=intent=%r", intent)
        return ignored

    if direction == "credit":
        logger.info("parse-sms: IGNORED reason=credit")
        return ignored

    if amount <= 0:
        logger.info("parse-sms: IGNORED reason=non_positive_amount amount=%s", amount)
        return ignored

    is_merchant = source_type.lower() == "merchant"
    mapping = storage.load_known_entities(settings, uid)

    category = ""
    status: Literal["SUCCESS", "ACTION_REQUIRED", "IGNORED"] = "SUCCESS"

    logger.info(
        "parse-sms: debit txn entity=%r source_type=%r is_merchant=%s",
        entity_name,
        source_type,
        is_merchant,
    )

    if is_merchant:
        snippets = categorize.merchant_search_snippets(entity_name or "unknown merchant")
        try:
            category = groq_parser.categorize_from_snippets(
                llm=llm,
                entity_name=entity_name or "unknown merchant",
                snippets=snippets or entity_name,
            )
        except json.JSONDecodeError as e:
            raise HTTPException(
                status_code=502,
                detail="Model returned invalid JSON",
            ) from e
        except Exception as e:
            logger.exception("parse-sms: merchant categorization failed")
            raise HTTPException(status_code=502, detail=f"Groq LLM error: {e}") from e
    else:
        hit = storage.normalized_lookup(mapping, entity_name)
        if hit:
            category = hit
            logger.info("parse-sms: P2P known_entities hit category=%r", category)
        else:
            status = "ACTION_REQUIRED"
            logger.info("parse-sms: P2P ACTION_REQUIRED unknown entity=%r", entity_name)

    try:
        storage.append_expense(
            settings,
            uid,
            received_at_ms=req.receivedAtMillis,
            sender_address=req.senderAddress,
            amount=amount,
            currency=currency,
            category=category,
            entity_name=entity_name,
            is_merchant=is_merchant,
            status=status,
            counts_toward_daily_total=True,
        )
    except PermissionError as e:
        _raise_storage_permission(storage.resolved_expenses_path(settings, uid), e)

    daily_total = storage.daily_total_for_day(settings, uid, req.receivedAtMillis)

    resp = ParseSmsResponse(
        status=status,
        amount=amount,
        category=category,
        is_merchant=is_merchant,
        daily_total=daily_total,
        user_id=uid,
    )
    logger.info(
        "parse-sms: response status=%s amount=%s category=%r daily_total=%s",
        resp.status,
        resp.amount,
        resp.category,
        resp.daily_total,
    )
    return resp


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    _configure_app_logging(settings)
    logger.info("startup: LOG_LEVEL=%s data_dir=%s", settings.log_level, settings.data_dir)
    storage.migrate_legacy_flat_files(settings)
    probe = Path(settings.data_dir) / ".write_probe"
    try:
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError as e:
        logger.warning(
            "startup: data_dir may not be writable (%s): %s",
            Path(settings.data_dir).resolve(),
            e,
        )
    yield


app = FastAPI(title="AI Transaction Parser", lifespan=lifespan)


@app.post("/v1/parse-sms", response_model=ParseSmsResponse)
def parse_sms(req: ParseSmsRequest) -> ParseSmsResponse:
    return process_incoming_sms(get_settings(), req)


@app.get("/v1/expenses", response_model=None)
def list_expenses(
    api_key: str = Query(..., description="Same secret as POST body api_key"),
    user_id: str = Query(
        "default",
        description="Same tenant as parse-sms user_id (per device/account).",
    ),
    raw_csv: bool = Query(
        False,
        description="If true, return the raw CSV text (Content-Type: text/csv; charset=utf-8)",
    ),
):
    """Return all rows from the expense CSV (JSON by default)."""
    settings = get_settings()
    _verify_handshake(settings, api_key)
    uid = _user_id_or_400(user_id)
    rel = storage.expenses_file_display_path(settings, uid)
    if raw_csv:
        try:
            text = storage.read_expenses_csv_text(settings, uid)
        except PermissionError as e:
            logger.exception("list_expenses: cannot read csv")
            raise HTTPException(
                status_code=503,
                detail=f"Cannot read expense log (close apps locking the file): {rel}",
            ) from e
        name = f"{uid}_{settings.expenses_file}"
        return PlainTextResponse(
            content=text if text else "",
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'inline; filename="{name}"'},
        )
    try:
        rows = storage.load_all_expenses(settings, uid)
    except PermissionError as e:
        logger.exception("list_expenses: cannot read csv")
        raise HTTPException(
            status_code=503,
            detail=f"Cannot read expense log (close apps locking the file): {rel}",
        ) from e
    logger.info("list_expenses: user_id=%s row_count=%s", uid, len(rows))
    try:
        expenses = [ExpenseRecord.model_validate(r) for r in rows]
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Expense log has unexpected row shape: {e}",
        ) from e
    return ExpensesListResponse(
        user_id=uid,
        file=rel,
        row_count=len(expenses),
        expenses=expenses,
    )


@app.get("/v1/insights", response_model=InsightsResponse)
def expense_insights(
    api_key: str = Query(..., description="Same secret as POST body api_key"),
    user_id: str = Query(
        "default",
        description="Same tenant as parse-sms user_id.",
    ),
    tz: Annotated[
        list[str] | None,
        Query(
            description=(
                "IANA timezone id; repeat the parameter for multiple zones "
                "(e.g. tz=UTC&tz=Asia/Kolkata). Short aliases: IST, GMT."
            ),
        ),
    ] = None,
    timezones_csv: Annotated[
        str | None,
        Query(
            description="Comma-separated IANA zones, merged with repeated tz= (e.g. America/New_York,Europe/London)",
        ),
    ] = None,
) -> InsightsResponse:
    """Summarize logged expenses; day/month rollups for UTC, IST (default), and optional IANA zones."""
    settings = get_settings()
    _verify_handshake(settings, api_key)
    uid = _user_id_or_400(user_id)
    rel = storage.expenses_file_display_path(settings, uid)
    try:
        rows = storage.load_all_expenses(settings, uid)
    except PermissionError as e:
        logger.exception("insights: cannot read csv")
        raise HTTPException(
            status_code=503,
            detail=f"Cannot read expense log (close apps locking the file): {rel}",
        ) from e
    tz_params = _insights_timezone_params(tz, timezones_csv)
    try:
        payload = insights.build_insights_payload(rows, timezones=tz_params)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    payload["user_id"] = uid
    logger.info(
        "insights: user_id=%s row_count=%s timezones=%s",
        uid,
        len(rows),
        [z["timezone"] for z in payload["by_timezone"]],
    )
    try:
        return InsightsResponse.model_validate(payload)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Insights validation failed: {e}") from e


@app.post("/v1/register-entity", response_model=RegisterEntityResponse)
def register_entity(req: RegisterEntityRequest) -> RegisterEntityResponse:
    settings = get_settings()
    uid = _user_id_or_400(req.user_id)
    logger.info(
        "register-entity: user_id=%s entity_name=%r category=%r",
        uid,
        req.entity_name,
        req.category,
    )
    _verify_handshake(settings, req.api_key)
    try:
        storage.save_known_entity(settings, uid, req.entity_name, req.category)
    except PermissionError as e:
        _raise_storage_permission(storage.resolved_entities_path(settings, uid), e)
    logger.info("register-entity: ok")
    return RegisterEntityResponse(ok=True, user_id=uid)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
