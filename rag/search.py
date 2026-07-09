import re

import httpx

from bot.config import get_settings
from rag.indexer import get_vector_store

SYSTEM_PROMPT = (
    "Ты ассистент, который отвечает строго на основе предоставленного контекста. "
    "Если в контексте нет ответа, честно скажи, что данных недостаточно."
)


def _keyword_overlap_score(query: str, text: str) -> float:
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    if not words:
        return 0.0
    blob = text.lower()
    hits = sum(1 for word in words if word in blob)
    return hits / len(words)


def hybrid_search(query: str, k: int = 4) -> list[tuple[str, float]]:
    db = get_vector_store()
    pool = max(12, k * 4)
    raw = db.similarity_search_with_score(query, k=pool)
    if not raw:
        return []

    semantic = [(doc, -float(score)) for doc, score in raw]
    values = [score for _, score in semantic]
    mn, mx = min(values), max(values)

    combined: list[tuple[str, float]] = []
    for doc, sem_score in semantic:
        norm_sem = 1.0 if mn == mx else (sem_score - mn) / (mx - mn)
        kw = _keyword_overlap_score(query, doc.page_content)
        combined.append((doc.page_content, 0.7 * norm_sem + 0.3 * kw))

    combined.sort(key=lambda item: item[1], reverse=True)
    return combined[:k]


def _format_context(chunks: list[tuple[str, float]]) -> str:
    parts = []
    for idx, (text, score) in enumerate(chunks, start=1):
        parts.append(f"[Фрагмент {idx} | score={score:.2f}]\n{text.strip()}")
    return "\n\n".join(parts)


async def _ask_openai(query: str, context: str) -> str:
    settings = get_settings()
    if not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not set")

    payload = {
        "model": settings.OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Контекст:\n{context}\n\nВопрос: {query}",
            },
        ],
        "temperature": 0.2,
    }
    headers = {"Authorization": f"Bearer {settings.OPENAI_API_KEY}"}
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{settings.OPENAI_BASE_URL.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
    return data["choices"][0]["message"]["content"].strip()


async def _ask_ollama(query: str, context: str) -> str:
    settings = get_settings()
    payload = {
        "model": settings.OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Контекст:\n{context}\n\nВопрос: {query}",
            },
        ],
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
    return data["message"]["content"].strip()


def _answer_from_excerpts(query: str, chunks: list[tuple[str, float]]) -> str:
    if not chunks:
        return "В базе знаний пока нет релевантных документов. Добавьте PDF/TXT в папку data и выполните /reindex."

    lines = ["Нашёл релевантные фрагменты:\n"]
    for idx, (text, score) in enumerate(chunks, start=1):
        excerpt = text.strip()
        if len(excerpt) > 500:
            excerpt = excerpt[:500] + "..."
        lines.append(f"{idx}. (score={score:.2f}) {excerpt}")
    lines.append("\nДля генерации связного ответа укажите LLM_PROVIDER=openai или ollama в .env")
    return "\n".join(lines)


async def answer_question(query: str) -> str:
    chunks = hybrid_search(query, k=4)
    if not chunks:
        return "Не нашёл релевантных фрагментов. Проверьте, что документы проиндексированы командой /reindex."

    settings = get_settings()
    context = _format_context(chunks)

    if settings.LLM_PROVIDER == "openai":
        return await _ask_openai(query, context)
    if settings.LLM_PROVIDER == "ollama":
        return await _ask_ollama(query, context)
    return _answer_from_excerpts(query, chunks)
