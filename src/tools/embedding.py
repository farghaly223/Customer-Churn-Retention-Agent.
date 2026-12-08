"""Configurable embedding-function factory for the ChromaDB tool."""

import os


class EmbeddingConfigurationError(ValueError):
    """Raised when the embedding provider cannot be configured."""


def _get_openai_embeddings_class():
    try:
        from langchain_openai import OpenAIEmbeddings
    except ImportError as exc:
        raise EmbeddingConfigurationError(
            "The embedding provider needs langchain-openai. "
            "Install it with: pip install 'langchain-openai>=0.3,<1'"
        ) from exc
    return OpenAIEmbeddings


def get_embedding_function():
    """Return a LangChain-compatible embedding object.

    Supported providers:
      - ollama: uses Ollama's OpenAI-compatible endpoint
      - openai / openai_compatible: uses OpenAIEmbeddings
      - sentence_transformers: uses a local HuggingFace model if installed
    """
    provider = os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower()

    if provider in {"ollama", "openai", "openai_compatible"}:
        embeddings_class = _get_openai_embeddings_class()

        if provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
            return embeddings_class(
                model=model,
                base_url=base_url,
                api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
                check_embedding_ctx_length=False,
            )

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EmbeddingConfigurationError(
                "OPENAI_API_KEY is not set. Add it to .env or use "
                "EMBEDDING_PROVIDER=ollama."
            )
        model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        base_url = os.getenv("OPENAI_BASE_URL") or None
        extra_kwargs = {"check_embedding_ctx_length": False} if base_url else {}
        return embeddings_class(model=model, api_key=api_key, base_url=base_url, **extra_kwargs)

    if provider in {"sentence_transformers", "sentence-transformers", "huggingface"}:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise EmbeddingConfigurationError(
                "The sentence_transformers provider needs langchain-huggingface "
                "and sentence-transformers. Install them with: "
                "pip install 'langchain-huggingface>=0.1' sentence-transformers"
            ) from exc
        model_name = os.getenv(
            "SENTENCE_TRANSFORMER_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        return HuggingFaceEmbeddings(model_name=model_name)

    raise EmbeddingConfigurationError(
        "Unknown embedding provider. Use one of the supported providers. "
        "ollama, openai, openai_compatible, sentence_transformers."
    )
