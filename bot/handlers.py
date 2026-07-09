from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ContextTypes

from rag.indexer import build_or_update_index
from rag.search import answer_question


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Привет! Я RAG-бот по вашим документам.\n\n"
        "Команды:\n"
        "/reindex — переиндексировать файлы из папки data\n"
        "/ask <вопрос> — задать вопрос\n\n"
        "Положите PDF/TXT/MD в папку data и выполните /reindex."
    )


async def reindex(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_chat_action(ChatAction.TYPING)
    processed, chunks = build_or_update_index()
    await update.message.reply_text(
        f"Индексация завершена.\n"
        f"Обновлено файлов: {processed}\n"
        f"Добавлено чанков: {chunks}"
    )


async def ask_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = " ".join(context.args).strip()
    if not query:
        await update.message.reply_text("Использование: /ask ваш вопрос")
        return
    await _reply_with_answer(update, query)


async def plain_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return
    await _reply_with_answer(update, update.message.text.strip())


async def _reply_with_answer(update: Update, query: str) -> None:
    await update.message.reply_chat_action(ChatAction.TYPING)
    try:
        answer = await answer_question(query)
    except Exception as exc:
        answer = f"Ошибка при генерации ответа: {exc}"
    if len(answer) > 4000:
        answer = answer[:3990] + "..."
    await update.message.reply_text(answer)
