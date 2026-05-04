import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import Settings

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM = """You are a parser for Indian banking SMS. Output a single json object only (valid json).

Fields:
- intent: "Financial_Transaction" if money movement (UPI, debit card, NEFT, IMPS, ATM, etc.) else "Noise" for OTP, promo, KYC, spam.
- transaction_direction: "debit" if money left the user, "credit" if received, else "unknown".
- amount: numeric transaction amount only (no commas). null if unclear.
- currency: ISO code like INR when known, else null.
- entity_name: merchant display name, UPI VPA (name@bank), or counterparty. null if Noise.
- source_type: "Merchant" for businesses/brands/apps; "P2P" for person-to-person/UPI individuals; null if Noise.

Rules:
- Debit card / POS / online payment to a brand -> Merchant.
- UPI to person VPA (looks like x.y@bank) -> P2P unless clearly a merchant handle.
- Credits (salary, refunds) still Financial_Transaction but transaction_direction credit.

Respond with json only, no markdown."""

MERCHANT_CATEGORY_SYSTEM = """You categorize spending from search snippets for an Indian user.
Pick exactly one category from: Food, Travel, Shopping, Bills, Entertainment, Health, Transport, Groceries, Other.

Output a json object only, for example: {"category":"Food"}"""


def _extract_json_obj(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").split("```")[0].strip()
    return json.loads(text)


def get_chat_groq(settings: Settings) -> ChatGroq:
    """Groq LLM from `.env` (`GROQ_API_KEY` / `groq_api_key`) — never hardcode keys."""
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not configured")
    logger.debug("ChatGroq model=%s temperature=0.3 max_tokens=1024", settings.groq_model)
    return ChatGroq(
        model=settings.groq_model,
        temperature=0.3,
        max_tokens=1024,
        api_key=settings.groq_api_key,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


def _text_from_message_content(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif hasattr(block, "text") and isinstance(getattr(block, "text", None), str):
                parts.append(block.text)
        return "".join(parts)
    return str(content)


def _invoke_json(llm: ChatGroq, system: str, user: str) -> dict[str, Any]:
    msg = llm.invoke(
        [
            SystemMessage(content=system),
            HumanMessage(content=user),
        ],
    )
    raw = _text_from_message_content(msg.content).strip() or "{}"
    logger.debug("LLM raw json text (%s chars): %s", len(raw), raw[:1200] + ("…" if len(raw) > 1200 else ""))
    parsed = _extract_json_obj(raw)
    logger.debug("LLM parsed keys: %s", sorted(parsed.keys()))
    return parsed


def parse_transaction_sms(
    *,
    llm: ChatGroq,
    redacted_body: str,
) -> dict[str, Any]:
    user = f'SMS text after redaction:\n"""{redacted_body}"""'
    return _invoke_json(llm, EXTRACTION_SYSTEM, user)


def categorize_from_snippets(
    *,
    llm: ChatGroq,
    entity_name: str,
    snippets: str,
) -> str:
    user_msg = f'Entity: "{entity_name}"\nSearch snippets:\n{snippets[:6000]}'
    logger.info("categorize_from_snippets: entity=%r snippets_chars=%s", entity_name, len(snippets))
    data = _invoke_json(llm, MERCHANT_CATEGORY_SYSTEM, user_msg)
    cat = data.get("category")
    out = cat if isinstance(cat, str) else "Other"
    logger.info("categorize_from_snippets: category=%r", out)
    return out
