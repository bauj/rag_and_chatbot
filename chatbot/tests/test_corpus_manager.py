"""Tests for CorpusManager lazy loading, model sharing, and thread safety."""

import threading
import time
from unittest.mock import MagicMock

import pytest

from core.config import AgenticConfig, ChatbotConfig, EmbeddingConfig, RerankerConfig
from core.corpus_manager import CorpusManager, CorpusSpec


def _make_spec(
    name: str,
    emb_model: str = "ibm-granite/granite-embedding-97m-multilingual-r2",
    rer_model: str = "answerdotai/answerai-colbert-small-v1",
    rer_type: str = "late_interaction",
    with_reranker: bool = True,
    with_agentic: bool = True,
) -> CorpusSpec:
    cfg = ChatbotConfig(
        project_name=name,
        chromadb_path=f"/tmp/{name}/chromadb",
        embedding=EmbeddingConfig(model=emb_model, type="local"),
        reranker=RerankerConfig(model=rer_model, type=rer_type) if with_reranker else None,
        agentic=AgenticConfig() if with_agentic else None,
    )
    return CorpusSpec(name=name, chromadb_path=cfg.chromadb_path, config=cfg)


def _fake_chatbot_factory(calls: list, delay: float = 0.0):
    def _create(config, *, preloaded_embeddings=None, preloaded_reranker=None):
        if delay:
            time.sleep(delay)
        calls.append({
            "project_name": config.project_name,
            "preloaded_embeddings": preloaded_embeddings,
            "preloaded_reranker": preloaded_reranker,
        })
        bot = MagicMock()
        bot.config = config
        bot.embeddings = preloaded_embeddings if preloaded_embeddings is not None else object()
        bot.reranker = (
            preloaded_reranker
            if preloaded_reranker is not None
            else (object() if config.reranker is not None else None)
        )
        bot.vectorstore = MagicMock()
        bot.bm25_index = MagicMock()
        bot.corpus_rows = []
        return bot
    return _create


def test_empty_specs_raises():
    with pytest.raises(ValueError, match="at least one"):
        CorpusManager([])


def test_duplicate_names_raises():
    spec1 = _make_spec("alpha")
    spec2 = _make_spec("alpha")
    with pytest.raises(ValueError, match="Duplicate"):
        CorpusManager([spec1, spec2], preload_first=False)


def test_lazy_load_and_shared_model_caches():
    calls = []
    agentic_calls = []

    def _make_agentic(config, **kwargs):
        agentic_calls.append(config.project_name)
        return MagicMock(name=f"agentic_{config.project_name}")

    specs = [
        _make_spec("alpha", emb_model="sentence-transformers/all-MiniLM-L6-v2"),
        _make_spec("beta", emb_model="all-MiniLM-L6-v2"),  # canonical alias!
        _make_spec("gamma", emb_model="ibm-granite/granite-embedding-97m-multilingual-r2"),
    ]
    mgr = CorpusManager(
        specs,
        chatbot_cls=_fake_chatbot_factory(calls),
        agentic_cls=_make_agentic,
        preload_first=True,
    )

    assert mgr.corpus_names == ["alpha", "beta", "gamma"]
    assert mgr.default_corpus == "alpha"
    assert mgr.is_loaded("alpha")
    assert not mgr.is_loaded("beta")
    assert len(calls) == 1

    bot_a, ag_a = mgr.get("alpha")
    assert len(calls) == 1  # cached

    bot_b, ag_b = mgr.get("beta")
    assert len(calls) == 2
    # Beta reused alpha's embeddings AND reranker despite shorthand model name
    assert calls[1]["preloaded_embeddings"] is bot_a.embeddings
    assert calls[1]["preloaded_reranker"] is bot_a.reranker
    assert bot_b.embeddings is bot_a.embeddings
    assert bot_b.reranker is bot_a.reranker

    bot_c, ag_c = mgr.get("gamma")
    assert len(calls) == 3
    # Gamma has a different embedder -> fresh embeddings, same reranker -> reused
    assert calls[2]["preloaded_embeddings"] is None
    assert calls[2]["preloaded_reranker"] is bot_a.reranker
    assert bot_c.embeddings is not bot_a.embeddings
    assert bot_c.reranker is bot_a.reranker
    assert agentic_calls == ["alpha", "beta", "gamma"]


def test_concurrent_get_loads_only_once():
    calls = []
    specs = [_make_spec("alpha"), _make_spec("beta", with_agentic=False)]
    mgr = CorpusManager(
        specs,
        chatbot_cls=_fake_chatbot_factory(calls, delay=0.05),
        preload_first=False,
    )

    results = []
    errors = []

    def worker():
        try:
            results.append(mgr.get("beta"))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(calls) == 1
    assert len(results) == 6
    assert all(r is results[0] for r in results)


def test_unknown_corpus_raises_key_error():
    mgr = CorpusManager([_make_spec("alpha")], chatbot_cls=_fake_chatbot_factory([]), preload_first=False)
    with pytest.raises(KeyError):
        mgr.get("missing")
