"""Semantic retrieval over demo retention documents using ChromaDB."""

import os
import re
from pathlib import Path
from typing import Any

from src.env import load_env
from src.tools.common import failure, success
from src.tools.embedding import EmbeddingConfigurationError, get_embedding_function


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS_DIR = PROJECT_ROOT / "data" / "retention_documents"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
TOOL_NAME = "search_retention_documents"


def _chroma_dir() -> Path:
    load_env()
    configured = os.getenv("CHROMA_PERSIST_DIR")
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path
    return DEFAULT_CHROMA_DIR


def _collection_name() -> str:
    load_env()
    return os.getenv("CHROMA_COLLECTION", "retention_documents")


def _parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Parse the tiny `key: value` front-matter block used by demo files."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, flags=re.DOTALL)
    if not match:
        return {}, text.strip()

    metadata: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if value.lower() in {"true", "false"}:
            metadata[key] = value.lower() == "true"
        else:
            metadata[key] = value
    return metadata, match.group(2).strip()


def load_documents(docs_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Load numbered demo markdown files and their metadata."""
    directory = Path(docs_dir) if docs_dir else DEFAULT_DOCS_DIR
    if not directory.exists():
        return []

    documents = []
    for path in sorted(directory.glob("[0-9][0-9]_*.md")):
        metadata, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        metadata.setdefault("title", path.stem.replace("_", " ").title())
        metadata.setdefault("doc_type", "retention_document")
        metadata.setdefault("demo_data", True)
        metadata["document_id"] = path.stem
        metadata["source"] = path.name
        documents.append({"id": path.stem, "text": body, "metadata": metadata})
    return documents


def _split_long_paragraph(paragraph: str, chunk_size: int, overlap: int) -> list[str]:
    """Split one overlong paragraph on words, keeping a small overlap."""
    words = paragraph.split()
    chunks: list[str] = []
    start = 0
    total = len(words)

    while start < total:
        end = start
        length = 0
        while end < total:
            addition = len(words[end]) + (1 if end > start else 0)
            if length + addition > chunk_size:
                break
            length += addition
            end += 1

        if end == start:  # a single word longer than chunk_size
            end = start + 1
        chunks.append(" ".join(words[start:end]))
        if end >= total:
            break

        overlap_start = end
        overlap_length = 0
        while overlap_start > start:
            word = words[overlap_start - 1]
            addition = len(word) + (1 if overlap_length else 0)
            if overlap_length + addition > overlap:
                break
            overlap_length += addition
            overlap_start -= 1
        start = overlap_start if overlap_start < end else end

    return chunks


def split_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    """Split text on paragraphs, then hard-split any overlong paragraph."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    buffer = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(_split_long_paragraph(paragraph, chunk_size, overlap))
            continue

        candidate = f"{buffer}\n\n{paragraph}" if buffer else paragraph
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            buffer = paragraph

    if buffer:
        chunks.append(buffer)
    return chunks


def _import_chromadb():
    try:
        import chromadb
    except ModuleNotFoundError as exc:
        if exc.name == "chromadb":
            raise ImportError(
                "ChromaDB is not installed. Install it with: "
                "pip install 'chromadb>=0.5,<2'"
            ) from exc
        raise ImportError(f"ChromaDB dependency missing ({exc.name}): {exc}") from exc
    except ImportError as exc:
        raise ImportError(f"ChromaDB could not be imported: {exc}") from exc
    return chromadb


def _to_chroma_embedding_function(chromadb_module: Any, embedding_fn: Any) -> Any:
    """Adapt a LangChain Embeddings instance to ChromaDB's EmbeddingFunction protocol."""
    if callable(embedding_fn):
        return embedding_fn

    base_cls = getattr(chromadb_module, "EmbeddingFunction", object)

    class _LangChainEmbeddingAdapter(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self, embeddings: Any) -> None:
            self._embeddings = embeddings

        def __call__(self, input: list[str]) -> list[list[float]]:
            return self._embeddings.embed_documents(list(input))

        @staticmethod
        def name() -> str:
            return "langchain_embeddings"

        def get_config(self) -> dict[str, Any]:
            model = getattr(self._embeddings, "model", None) or getattr(
                self._embeddings, "model_name", "unknown"
            )
            return {"model": model}

        @staticmethod
        def build_from_config(config: dict[str, Any]) -> "_LangChainEmbeddingAdapter":
            return _LangChainEmbeddingAdapter(get_embedding_function())

        def default_space(self) -> str:
            return "cosine"

        def supported_spaces(self) -> list[str]:
            return ["cosine", "l2", "ip"]

    try:
        from chromadb.utils.embedding_functions import register_embedding_function

        _LangChainEmbeddingAdapter = register_embedding_function(_LangChainEmbeddingAdapter)
    except Exception:
        pass

    return _LangChainEmbeddingAdapter(embedding_fn)


def semantic_search(query: str, k: int = 4) -> dict:
    """Return relevant demo passages, or an honest error if unavailable."""
    load_env()
    if not isinstance(query, str) or not query.strip():
        return failure(TOOL_NAME, "invalid_input", "query must be a non-empty string.")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        return failure(TOOL_NAME, "invalid_input", "k must be a positive integer.")
    k = min(k, 10)

    try:
        chromadb = _import_chromadb()
    except ImportError as exc:
        return failure(TOOL_NAME, "dependency_missing", str(exc))

    try:
        embedding_function = _to_chroma_embedding_function(
            chromadb, get_embedding_function()
        )
    except EmbeddingConfigurationError as exc:
        return failure(TOOL_NAME, "configuration_missing", str(exc))
    except Exception as exc:
        return failure(
            TOOL_NAME,
            "configuration_missing",
            "Could not create the embedding function.",
            {"exception_type": type(exc).__name__},
        )

    collection_name = _collection_name()
    try:
        client = chromadb.PersistentClient(path=str(_chroma_dir()))
        collection = client.get_collection(
            name=collection_name,
            embedding_function=embedding_function,
        )
    except Exception as exc:
        return failure(
            TOOL_NAME,
            "index_not_built",
            "The ChromaDB collection is not available. Build it later with "
            "`python -m scripts.build_chroma_index`.",
            {"exception_type": type(exc).__name__},
        )

    try:
        if collection.count() == 0:
            return failure(
                TOOL_NAME,
                "index_not_built",
                "The ChromaDB collection is empty. Build it later with "
                "`python -m scripts.build_chroma_index`.",
                {"collection": collection_name},
            )
        raw = collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        return failure(
            TOOL_NAME,
            "chroma_query_failed",
            "ChromaDB could not search the collection. Check the embedding service and index.",
            {"exception_type": type(exc).__name__},
        )

    ids = (raw.get("ids") or [[]])[0]
    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]
    passages = [
        {
            "id": ids[index] if index < len(ids) else None,
            "text": documents[index] if index < len(documents) else "",
            "metadata": metadatas[index] if index < len(metadatas) else {},
            "distance": distances[index] if index < len(distances) else None,
        }
        for index in range(len(documents))
    ]
    return success(
        TOOL_NAME,
        {
            "query": query,
            "k": k,
            "collection": collection_name,
            "passages": passages,
        },
    )


def build_index(reset: bool = False, docs_dir: Path | str | None = None) -> dict:
    """Build the ChromaDB index. This is the only function that writes data."""
    load_env()
    try:
        chromadb = _import_chromadb()
    except ImportError as exc:
        return failure(TOOL_NAME, "dependency_missing", str(exc))

    try:
        embedding_function = _to_chroma_embedding_function(
            chromadb, get_embedding_function()
        )
    except EmbeddingConfigurationError as exc:
        return failure(TOOL_NAME, "configuration_missing", str(exc))
    except Exception as exc:
        return failure(
            TOOL_NAME,
            "configuration_missing",
            f"Could not create the embedding function: {exc}",
        )

    documents = load_documents(docs_dir)
    if not documents:
        return failure(
            TOOL_NAME,
            "documents_missing",
            "No numbered demo retention documents were found.",
        )

    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for document in documents:
        chunks = split_text(document["text"])
        for index, chunk in enumerate(chunks):
            ids.append(f"{document['id']}-chunk-{index:03d}")
            texts.append(chunk)
            metadatas.append(
                {
                    **document["metadata"],
                    "chunk_index": index,
                    "demo_data": True,
                }
            )

    collection_name = _collection_name()
    try:
        client = chromadb.PersistentClient(path=str(_chroma_dir()))
        if reset:
            try:
                client.delete_collection(collection_name)
            except Exception:
                pass
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=embedding_function,
        )
        collection.add(ids=ids, documents=texts, metadatas=metadatas)
    except Exception as exc:
        return failure(
            TOOL_NAME,
            "index_build_failed",
            f"Could not build the ChromaDB index: {exc}",
            {"collection": collection_name},
        )

    return success(
        TOOL_NAME,
        {
            "collection": collection_name,
            "documents": len(documents),
            "chunks": len(ids),
            "persist_dir": str(_chroma_dir()),
        },
    )
