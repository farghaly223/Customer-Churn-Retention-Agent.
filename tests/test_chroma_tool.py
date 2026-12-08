import os
import unittest
from unittest.mock import patch


class ChromaToolTests(unittest.TestCase):
    def test_demo_documents_are_loaded_and_labelled(self):
        from src.tools.chroma_tool import load_documents

        documents = load_documents()

        self.assertGreaterEqual(len(documents), 4)
        for document in documents:
            self.assertIn("text", document)
            self.assertIn("metadata", document)
            self.assertTrue(document["metadata"]["demo_data"])
            self.assertIn("title", document["metadata"])
            self.assertIn("doc_type", document["metadata"])

    def test_split_text_respects_chunk_size_and_overlap_budget(self):
        from src.tools.chroma_tool import split_text

        text = "Short opening paragraph.\n\n" + ("retention offer " * 120)
        chunks = split_text(text, chunk_size=120, overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.strip() for chunk in chunks))
        self.assertTrue(all(len(chunk) <= 140 for chunk in chunks))
        self.assertTrue(any("Short opening paragraph." in chunk for chunk in chunks))

    def test_semantic_search_returns_honest_error_without_index(self):
        from src.tools import chroma_tool

        with (
            patch.object(chroma_tool, "_import_chromadb") as imported,
            patch.object(chroma_tool, "_to_chroma_embedding_function"),
            patch.object(chroma_tool, "get_embedding_function"),
        ):
            imported.return_value.PersistentClient.return_value.get_collection.side_effect = (
                ValueError("No collection")
            )
            result = chroma_tool.semantic_search("offers for monthly contract customers", k=2)

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "index_not_built")

    def test_invalid_embedding_provider_raises_clear_error(self):
        from src.tools.embedding import EmbeddingConfigurationError, get_embedding_function

        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "not-a-real-provider"}):
            with self.assertRaises(EmbeddingConfigurationError):
                get_embedding_function()

    def test_registry_dispatches_chroma_tool(self):
        from src.tools import execute_tool
        from src.tools.common import success

        expected = success("search_retention_documents", {"passages": [{"text": "Demo policy"}]})
        with patch("src.tools.semantic_search", return_value=expected):
            result = execute_tool(
                "search_retention_documents",
                {"query": "offers for monthly contract customers", "k": 2},
            )

        self.assertEqual(result, expected)

    def test_ollama_embeddings_disable_tiktoken_ctx_length_check(self):
        import src.tools.embedding as embedding_mod

        captured = {}

        class DummyEmbeddings:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        with (
            patch.dict(os.environ, {"EMBEDDING_PROVIDER": "ollama", "OLLAMA_EMBED_MODEL": "nomic-embed-text"}),
            patch.object(embedding_mod, "_get_openai_embeddings_class", return_value=DummyEmbeddings),
        ):
            embedding_mod.get_embedding_function()

        self.assertEqual(captured["model"], "nomic-embed-text")
        self.assertFalse(captured["check_embedding_ctx_length"])

    def test_langchain_embeddings_are_adapted_to_callable_chroma_function(self):
        from types import SimpleNamespace
        from src.tools.chroma_tool import _to_chroma_embedding_function

        class FakeLangChainEmbeddings:
            model = "nomic-embed-text"

            def embed_documents(self, texts):
                return [[float(len(t))] for t in texts]

        fake_chromadb = SimpleNamespace(EmbeddingFunction=object)
        adapted = _to_chroma_embedding_function(fake_chromadb, FakeLangChainEmbeddings())

        self.assertTrue(callable(adapted))
        self.assertEqual(adapted(["abc", "de"]), [[3.0], [2.0]])
        self.assertEqual(adapted.get_config()["model"], "nomic-embed-text")


if __name__ == "__main__":
    unittest.main()
