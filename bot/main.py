import logging

from telegram.ext import Application, CommandHandler, MessageHandler, filters

from bot.config import get_settings
from bot.handlers import ask_command, plain_text, reindex, start

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    app = (
        Application.builder()
        .token(settings.TELEGRAM_BOT_TOKEN)
        .build()
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reindex", reindex))
    app.add_handler(CommandHandler("ask", ask_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, plain_text))

    logger.info("Telegram RAG bot started")
    app.run_polling()


if __name__ == "__main__":
    main()
