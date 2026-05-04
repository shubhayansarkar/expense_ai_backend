import logging

from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)


def merchant_search_snippets(entity_name: str, *, max_results: int = 5) -> str:
    query = f"{entity_name} India company merchant what business"
    chunks: list[str] = []
    logger.info("merchant_search: entity=%r query=%r", entity_name, query)
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                body = r.get("body") or ""
                title = r.get("title") or ""
                if title or body:
                    chunks.append(f"{title}\n{body}")
    except Exception:
        logger.exception("merchant_search: DDG failed for entity=%r", entity_name)
        return ""
    out = "\n---\n".join(chunks)
    logger.debug(
        "merchant_search: snippets_chars=%s preview=%r",
        len(out),
        out[:400] + ("…" if len(out) > 400 else ""),
    )
    return out
