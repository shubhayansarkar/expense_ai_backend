import csv
import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_lock = threading.Lock()

USER_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


def sanitize_user_id(raw: str | None) -> str:
    """Filesystem-safe tenant id; empty → ``default`` (backward compatible)."""
    if raw is None:
        return "default"
    s = str(raw).strip()
    if not s:
        return "default"
    if not USER_ID_PATTERN.fullmatch(s):
        raise ValueError(
            "user_id must be 1–128 chars, start with letter or digit, "
            "and contain only letters, digits, dot, underscore, hyphen.",
        )
    return s


def _users_root(settings: Any) -> Path:
    return Path(settings.data_dir) / "users"


def _user_dir(settings: Any, user_id: str) -> Path:
    uid = sanitize_user_id(user_id)
    return _users_root(settings) / uid


def _entities_path(settings: Any, user_id: str) -> Path:
    return _user_dir(settings, user_id) / settings.known_entities_file


def _expenses_path(settings: Any, user_id: str) -> Path:
    return _user_dir(settings, user_id) / settings.expenses_file


def ensure_users_container(settings: Any) -> None:
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    _users_root(settings).mkdir(parents=True, exist_ok=True)


def migrate_legacy_flat_files(settings: Any) -> None:
    """Move legacy ``data/expenses.csv`` into ``data/users/default/`` once."""
    base = Path(settings.data_dir)
    ensure_users_container(settings)
    default_dir = _user_dir(settings, "default")
    default_dir.mkdir(parents=True, exist_ok=True)

    legacy_exp = base / settings.expenses_file
    legacy_ent = base / settings.known_entities_file
    dest_exp = _expenses_path(settings, "default")
    dest_ent = _entities_path(settings, "default")

    with _lock:
        if legacy_exp.exists() and not dest_exp.exists():
            legacy_exp.replace(dest_exp)
            logger.info("migrated legacy %s -> %s", legacy_exp, dest_exp)
        if legacy_ent.exists() and not dest_ent.exists():
            legacy_ent.replace(dest_ent)
            logger.info("migrated legacy %s -> %s", legacy_ent, dest_ent)
        if not dest_ent.exists():
            dest_ent.write_text("{}", encoding="utf-8")


def ensure_user_data(settings: Any, user_id: str) -> None:
    """Ensure per-user directory and empty ``known_entities`` when missing."""
    ensure_users_container(settings)
    ud = _user_dir(settings, user_id)
    ud.mkdir(parents=True, exist_ok=True)
    ep = _entities_path(settings, user_id)
    if not ep.exists():
        ep.write_text("{}", encoding="utf-8")


def load_known_entities(settings: Any, user_id: str) -> dict[str, str]:
    ensure_user_data(settings, user_id)
    path = _entities_path(settings, user_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items()}


def save_known_entity(settings: Any, user_id: str, entity_name: str, category: str) -> None:
    ensure_user_data(settings, user_id)
    path = _entities_path(settings, user_id)
    key = entity_name.strip()
    if not key:
        raise ValueError("entity_name is empty")
    uid = sanitize_user_id(user_id)
    with _lock:
        mapping = load_known_entities(settings, uid)
        mapping[key] = category.strip()
        path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("saved known_entities user=%s: %s -> %s", uid, key, category.strip())


def append_expense(
    settings: Any,
    user_id: str,
    *,
    received_at_ms: int,
    sender_address: str,
    amount: float,
    currency: str,
    category: str,
    entity_name: str,
    is_merchant: bool,
    status: str,
    counts_toward_daily_total: bool,
) -> None:
    ensure_user_data(settings, user_id)
    uid = sanitize_user_id(user_id)
    path = _expenses_path(settings, uid)
    row = {
        "received_at_ms": received_at_ms,
        "sender_address": sender_address,
        "amount": amount,
        "currency": currency,
        "category": category,
        "entity_name": entity_name,
        "is_merchant": is_merchant,
        "status": status,
        "counts_toward_daily_total": counts_toward_daily_total,
    }
    with _lock:
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)
    logger.debug(
        "append_expense user=%s: ms=%s entity=%r amount=%s status=%s",
        uid,
        received_at_ms,
        entity_name,
        amount,
        status,
    )


def _coerce_expense_row(raw: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = dict(raw)
    try:
        out["received_at_ms"] = int(raw.get("received_at_ms") or 0)
    except ValueError:
        out["received_at_ms"] = 0
    try:
        out["amount"] = float(raw.get("amount") or 0)
    except ValueError:
        out["amount"] = 0.0
    im = str(raw.get("is_merchant", "")).lower()
    out["is_merchant"] = im in ("true", "1")
    ctd = str(raw.get("counts_toward_daily_total", "")).lower()
    out["counts_toward_daily_total"] = ctd in ("true", "1")
    out.setdefault("sender_address", raw.get("sender_address") or "")
    out.setdefault("currency", raw.get("currency") or "")
    out.setdefault("category", raw.get("category") or "")
    out.setdefault("entity_name", raw.get("entity_name") or "")
    out.setdefault("status", raw.get("status") or "")
    return out


def load_all_expenses(settings: Any, user_id: str) -> list[dict[str, Any]]:
    """Load every row from this user's expenses.csv."""
    ensure_user_data(settings, user_id)
    uid = sanitize_user_id(user_id)
    path = _expenses_path(settings, uid)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with _lock:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                if raw is None:
                    continue
                rows.append(_coerce_expense_row(raw))
    return rows


def read_expenses_csv_text(settings: Any, user_id: str) -> str:
    """Full CSV text for this user."""
    ensure_user_data(settings, user_id)
    uid = sanitize_user_id(user_id)
    path = _expenses_path(settings, uid)
    if not path.exists():
        return ""
    with _lock:
        return path.read_text(encoding="utf-8")


def daily_total_for_day(settings: Any, user_id: str, received_at_ms: int) -> float:
    """Sum debits for UTC calendar day for this user."""
    ensure_user_data(settings, user_id)
    uid = sanitize_user_id(user_id)
    path = _expenses_path(settings, uid)
    if not path.exists():
        return 0.0
    day = datetime.fromtimestamp(received_at_ms / 1000.0, tz=timezone.utc).date()
    total = 0.0
    with _lock:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("counts_toward_daily_total", "").lower() not in ("true", "1"):
                    continue
                try:
                    ts = int(row.get("received_at_ms") or 0)
                except ValueError:
                    continue
                rday = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).date()
                if rday != day:
                    continue
                try:
                    total += float(row.get("amount") or 0)
                except ValueError:
                    continue
    return round(total, 2)


def normalized_lookup(mapping: dict[str, str], entity_name: str) -> str | None:
    if not entity_name:
        return None
    if entity_name in mapping:
        return mapping[entity_name]
    lower = entity_name.strip().lower()
    for k, v in mapping.items():
        if k.strip().lower() == lower:
            return v
    return None


def expenses_file_display_path(settings: Any, user_id: str) -> str:
    """Human-readable relative path for API responses."""
    uid = sanitize_user_id(user_id)
    return str(Path(settings.data_dir) / "users" / uid / settings.expenses_file)


def resolved_expenses_path(settings: Any, user_id: str) -> Path:
    return _expenses_path(settings, user_id).resolve()


def resolved_entities_path(settings: Any, user_id: str) -> Path:
    return _entities_path(settings, user_id).resolve()
