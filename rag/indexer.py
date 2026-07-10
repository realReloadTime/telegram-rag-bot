import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from bot.config import get_settings


def _file_hash(path: str) -> str:
    hasher = hashlib.md5()
    with open(path, "rb") as file:
        hasher.update(file.read())
    return hasher.hexdigest()


def _load_documents(file_path: str) -> list[Document]:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()


def _split_documents(documents: list[Document], source: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        chunk.metadata["source"] = source
    return [chunk for chunk in chunks if len(chunk.page_content.strip()) >= 40]


def _history_path(chroma_dir: str) -> Path:
    return Path(chroma_dir) / "processing_history.json"


def _load_history(chroma_dir: str) -> dict:
    path = _history_path(chroma_dir)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_history(chroma_dir: str, history: dict) -> None:
    path = _history_path(chroma_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def _collect_source_files(data_dir: str) -> list[str]:
    files: list[str] = []
    for root, _, names in os.walk(data_dir):
        for name in names:
            if name.lower().endswith((".pdf", ".txt", ".md")):
                files.append(os.path.join(root, name))
    return sorted(files)


def get_vector_store() -> Chroma:
    settings = get_settings()
    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    return Chroma(
        persist_directory=str(settings.resolve_path(settings.CHROMA_DIR)),
        embedding_function=embeddings,
    )


def build_or_update_index() -> tuple[int, int]:
    """Возвращает (число обработанных файлов, число добавленных чанков)."""
    settings = get_settings()
    data_dir = settings.resolve_path(settings.DATA_DIR)
    chroma_dir = settings.resolve_path(settings.CHROMA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    db = get_vector_store()
    history = _load_history(str(chroma_dir))
    source_files = _collect_source_files(str(data_dir))

    processed_files = 0
    added_chunks = 0

    for file_path in source_files:
        current_hash = _file_hash(file_path)
        if history.get(file_path, {}).get("hash") == current_hash:
            continue

        if file_path in history:
            try:
                db.delete(where={"source": file_path})
            except Exception:
                pass

        docs = _split_documents(_load_documents(file_path), file_path)
        if docs:
            db.add_documents(docs)
            added_chunks += len(docs)

        history[file_path] = {
            "hash": current_hash,
            "processed_at": datetime.now().isoformat(),
            "chunk_count": len(docs),
        }
        processed_files += 1

    _save_history(str(chroma_dir), history)
    return processed_files, added_chunks
