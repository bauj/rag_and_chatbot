import json
import sys
from unittest.mock import MagicMock, patch

import pytest

# Gradio may not be installed in test environments; stub it out so WebUI can be imported
if "gradio" not in sys.modules:
    sys.modules["gradio"] = MagicMock()

from pathlib import Path
CHATBOT_DIR = Path(__file__).parent.parent
if str(CHATBOT_DIR) not in sys.path:
    sys.path.insert(0, str(CHATBOT_DIR))

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import PromptTemplate


def _fake_vectorstore_from_rows(rows):
    """Build a minimal fake Chroma vectorstore exposing _collection for load_corpus_rows."""
    ids = [f"{i:06d}" for i in range(len(rows))]
    docs = [r.get("content", "") for r in rows]
    metas = []
    for i, r in enumerate(rows):
        m = r.get("metadata", {})
        metas.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "doc_type": r.get("doc_type", ""),
            "hierarchy": r.get("hierarchy", ""),
            "chunk_id": r.get("chunk_id", i),
            "module": r.get("module", ""),
            "doc_category": r.get("doc_category", ""),
            "parent_doc_id": m.get("parent_doc_id", ""),
            "chunk_position": m.get("chunk_position", ""),
            "quality_score": m.get("quality_score", 0.0),
            "has_code": m.get("has_code", False),
            "section_id": m.get("section_id", ""),
        })

    col = MagicMock()
    col.count.return_value = len(ids)

    def _get(limit=None, offset=0, include=None):
        end = offset + limit if limit is not None else len(ids)
        return {
            "ids": ids[offset:end],
            "documents": docs[offset:end],
            "metadatas": metas[offset:end],
        }

    col.get.side_effect = _get
    vs = MagicMock()
    vs._collection = col
    return vs


def _bare_chatbot(bm25_index=None, vectorstore=None):
    """
    Build a DocumentationChatbot instance without running __init__ (which
    loads a real ChromaDB + LLM). Only sets the attributes _hybrid_retrieve needs.
    """
    from core.rag_chatbot import DocumentationChatbot
    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.bm25_index = bm25_index
    bot.vectorstore = vectorstore
    bot.config = MagicMock()
    return bot


def test_hybrid_retrieve_returns_vector_docs_when_bm25_disabled():
    bot = _bare_chatbot(bm25_index=None)
    vector_docs = [Document(page_content="a", metadata={"url": "u1", "section_id": "s1", "chunk_position": "1/1"})]
    result = bot._hybrid_retrieve("query", vector_docs, k=5, module_filter=None, doc_category_filter=None)
    assert result == vector_docs


def test_hybrid_retrieve_fuses_bm25_and_vector_results():
    bm25_doc = Document(page_content="bm25 hit", metadata={"url": "u2", "section_id": "s2", "chunk_position": "1/1"})
    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = [bm25_doc]

    bot = _bare_chatbot(bm25_index=fake_bm25)
    vector_docs = [Document(page_content="vector hit", metadata={"url": "u1", "section_id": "s1", "chunk_position": "1/1"})]

    result = bot._hybrid_retrieve("query", vector_docs, k=5, module_filter="SHAPER", doc_category_filter="dev")

    fake_bm25.search.assert_called_once_with("query", k=5, module_filter="SHAPER", doc_category_filter="dev")
    result_urls = {d.metadata["url"] for d in result}
    assert result_urls == {"u1", "u2"}


def test_hybrid_retrieve_noop_preserves_vector_doc_order():
    """With BM25 disabled, _hybrid_retrieve must not reorder or drop vector docs."""
    bot = _bare_chatbot(bm25_index=None)
    vector_docs = [
        Document(page_content=f"doc {i}", metadata={"url": f"u{i}", "section_id": f"s{i}", "chunk_position": "1/1"})
        for i in range(5)
    ]
    result = bot._hybrid_retrieve("q", vector_docs, k=40, module_filter=None, doc_category_filter=None)
    assert result == vector_docs


def test_hybrid_retrieve_skips_bm25_when_runtime_disabled():
    """A loaded BM25 index must still be bypassed when the UI toggle is off."""
    fake_bm25 = MagicMock()
    bot = _bare_chatbot(bm25_index=fake_bm25)
    vector_docs = [Document(page_content="a", metadata={"url": "u1", "section_id": "s1", "chunk_position": "1/1"})]

    result = bot._hybrid_retrieve(
        "query", vector_docs, k=5, module_filter=None,
        doc_category_filter=None, bm25_enabled=False,
    )

    fake_bm25.search.assert_not_called()
    assert result == vector_docs


# ---------------------------------------------------------------------------
# retrieve_k: per-channel retrieval depth decoupled from the reranker pool (k)
#
# reciprocal_rank_fusion([dense_k, bm25_k], k) merges two k-length lists and
# truncates the result back to k, so each channel effectively contributes only
# ~k/2 of its candidates to the fused pool. A doc ranked outside that in only
# one channel never reaches the pool even when a deeper look would find it —
# measured on the real corpus: a target chunk sat at dense rank 46-47 / BM25
# rank 44, inside both channels' top-60/80, and still missed the fused pool
# when retrieve depth == pool size. retrieve_k lets each channel search deeper
# without growing k (the reranker cost driver).
# ---------------------------------------------------------------------------

def test_hybrid_retrieve_uses_retrieve_k_for_bm25_search_depth():
    """retrieve_k, not k, sets how deep BM25 is asked to search."""
    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = []
    bot = _bare_chatbot(bm25_index=fake_bm25)
    vector_docs = [Document(page_content="v", metadata={"url": "u1", "section_id": "s1", "chunk_position": "1/1"})]

    bot._hybrid_retrieve(
        "query", vector_docs, k=5, module_filter=None, doc_category_filter=None, retrieve_k=80,
    )

    fake_bm25.search.assert_called_once_with("query", k=80, module_filter=None, doc_category_filter=None)


def test_hybrid_retrieve_retrieve_k_defaults_to_k_when_unset():
    """Backwards compatibility: omitting retrieve_k reproduces today's behaviour."""
    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = []
    bot = _bare_chatbot(bm25_index=fake_bm25)
    vector_docs = [Document(page_content="v", metadata={"url": "u1", "section_id": "s1", "chunk_position": "1/1"})]

    bot._hybrid_retrieve("query", vector_docs, k=5, module_filter=None, doc_category_filter=None)

    fake_bm25.search.assert_called_once_with("query", k=5, module_filter=None, doc_category_filter=None)


def test_hybrid_retrieve_still_truncates_fused_pool_to_k_regardless_of_retrieve_k():
    """Deeper per-channel search must not inflate the reranker pool size."""
    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = [
        Document(page_content=f"b{i}", metadata={"url": f"b{i}", "section_id": f"b{i}", "chunk_position": "1/1"})
        for i in range(80)
    ]
    bot = _bare_chatbot(bm25_index=fake_bm25)
    vector_docs = [
        Document(page_content=f"v{i}", metadata={"url": f"v{i}", "section_id": f"v{i}", "chunk_position": "1/1"})
        for i in range(80)
    ]

    result = bot._hybrid_retrieve(
        "query", vector_docs, k=5, module_filter=None, doc_category_filter=None, retrieve_k=80,
    )

    assert len(result) == 5


def test_hybrid_retrieve_retrieve_k_recovers_doc_beyond_pool_k():
    """
    The measured recall leak, reproduced: a doc ranked 46th (index 45) in both
    the dense and BM25 channels reaches the fused pool when each channel is
    searched to retrieve_k=80, but is invisible to both channels — and so to
    fusion — when retrieval depth is left at the pool size (k=40), today's
    behaviour and the backwards-compatible default when retrieve_k is unset.
    """
    target = Document(page_content="target", metadata={"url": "target", "section_id": "target", "chunk_position": "1/1"})

    def _filler(prefix, n):
        return [
            Document(page_content=f"{prefix}{i}", metadata={"url": f"{prefix}{i}", "section_id": f"{prefix}{i}", "chunk_position": "1/1"})
            for i in range(n)
        ]

    # target sits at index 45 (rank 46) in both channels' full 80-deep ranking.
    dense_full = _filler("v", 45) + [target] + _filler("v_tail", 34)
    bm25_full = _filler("b", 45) + [target] + _filler("b_tail", 34)

    fake_bm25 = MagicMock()
    fake_bm25.search.side_effect = lambda query, k, module_filter=None, doc_category_filter=None: bm25_full[:k]
    bot = _bare_chatbot(bm25_index=fake_bm25)

    # New behaviour: vector retriever and BM25 both searched to retrieve_k=80.
    result_deep = bot._hybrid_retrieve(
        "query", dense_full, k=40, module_filter=None, doc_category_filter=None, retrieve_k=80,
    )
    assert "target" in {d.metadata["url"] for d in result_deep}

    # Old / backwards-compatible behaviour: both channels limited to the pool size (40).
    result_shallow = bot._hybrid_retrieve(
        "query", dense_full[:40], k=40, module_filter=None, doc_category_filter=None,
    )
    assert "target" not in {d.metadata["url"] for d in result_shallow}


# ---------------------------------------------------------------------------
# Title/identifier channel: a third RRF list, gated by title_boost_enabled
#
# A question naming a class is an entity lookup, not a semantic search: the
# discriminating identifier is one token among ~150 in a chunk's body (diluted
# further by every subclass page that mentions the parent class) but is the
# whole of the page's title. RRF only looks at rank, so even a short,
# high-precision title list can out-rank a body/dense channel where the same
# page is buried at rank 40+.
# ---------------------------------------------------------------------------

def test_hybrid_retrieve_skips_title_channel_by_default():
    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = []
    bot = _bare_chatbot(bm25_index=fake_bm25)
    vector_docs = [Document(page_content="v", metadata={"url": "u1", "section_id": "s1", "chunk_position": "1/1"})]

    bot._hybrid_retrieve("query", vector_docs, k=5, module_filter=None, doc_category_filter=None)

    fake_bm25.search_titles.assert_not_called()


def test_hybrid_retrieve_adds_title_channel_when_enabled():
    title_doc = Document(page_content="class summary", metadata={"url": "u3", "section_id": "s3", "chunk_position": "1/4"})
    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = []
    fake_bm25.search_titles.return_value = [title_doc]
    bot = _bare_chatbot(bm25_index=fake_bm25)
    vector_docs = [Document(page_content="v", metadata={"url": "u1", "section_id": "s1", "chunk_position": "1/1"})]

    result = bot._hybrid_retrieve(
        "ModelAPI_Feature", vector_docs, k=5, module_filter=None, doc_category_filter=None,
        bm25_enabled=False, title_boost_enabled=True,
    )

    fake_bm25.search_titles.assert_called_once_with(
        "ModelAPI_Feature", k=10, module_filter=None, doc_category_filter=None,
    )
    assert "u3" in {d.metadata["url"] for d in result}


def test_hybrid_retrieve_title_channel_promotes_a_deeply_buried_page():
    """
    The reason this channel exists: a page ranked 21st in dense search (and
    absent from body BM25) should reach rank 0 of the fused pool once the
    title channel places it at rank 0 of its own short list.
    """
    target = Document(page_content="deep hit", metadata={"url": "target", "section_id": "target", "chunk_position": "1/1"})
    filler_vector = [
        Document(page_content=f"v{i}", metadata={"url": f"v{i}", "section_id": f"v{i}", "chunk_position": "1/1"})
        for i in range(20)
    ]
    vector_docs = filler_vector + [target]

    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = []
    fake_bm25.search_titles.return_value = [target]

    bot = _bare_chatbot(bm25_index=fake_bm25)
    result = bot._hybrid_retrieve(
        "ModelAPI_Feature", vector_docs, k=5, module_filter=None, doc_category_filter=None,
        bm25_enabled=False, title_boost_enabled=True,
    )

    assert result[0].metadata["url"] == "target"


# ---------------------------------------------------------------------------
# _create_chain: k_retrieve sets the vector retriever's search depth,
# decoupled from k (the reranker pool). Deep dive must stay untouched — it
# deliberately bypasses rerank/BM25/HyDE and keeps using k_deep_dive.
# ---------------------------------------------------------------------------

def _chain_bot(k_retrieve=None, bm25_index=None):
    """
    Build a DocumentationChatbot with just enough real/stub attributes for
    _create_chain() to run end to end without loading a real ChromaDB or LLM:
    base_prompt is a real PromptTemplate (LCEL needs a real Runnable to pipe
    through) and _initialize_llm returns a RunnableLambda stand-in.
    """
    from core.rag_chatbot import DocumentationChatbot
    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(
        k_standard=40, k_deep_dive=60, k_retrieve=k_retrieve,
        deep_dive_batch_size=10, top_n_after_rerank=15,
        bm25_enabled=bm25_index is not None, title_boost_enabled=False,
        temperature=0.0, max_tokens=2000, project_name="P",
    )
    bot.reranker = None
    bot.hyde_llm = None
    bot.bm25_index = bm25_index
    bot.base_prompt = PromptTemplate.from_template("{context} {question}")
    bot._initialize_llm = MagicMock(return_value=RunnableLambda(lambda x: "stub"))
    bot.vectorstore = MagicMock()
    return bot


def test_create_chain_uses_k_retrieve_for_vector_search_depth():
    """k_retrieve, not k_standard, sets the Chroma retriever's per-channel depth."""
    bot = _chain_bot(k_retrieve=80)
    bot._create_chain()
    kwargs = bot.vectorstore.as_retriever.call_args.kwargs
    assert kwargs["search_kwargs"]["k"] == 80


def test_create_chain_defaults_retrieve_depth_to_pool_k_when_k_retrieve_unset():
    """Backwards compatible: k_retrieve=None reproduces today's behaviour."""
    bot = _chain_bot(k_retrieve=None)
    bot._create_chain()
    kwargs = bot.vectorstore.as_retriever.call_args.kwargs
    assert kwargs["search_kwargs"]["k"] == 40


def test_create_chain_deep_dive_ignores_k_retrieve():
    """Deep dive deliberately bypasses this pipeline; it must keep using k_deep_dive."""
    bot = _chain_bot(k_retrieve=80)
    bot._create_chain(deep_dive=True)
    kwargs = bot.vectorstore.as_retriever.call_args.kwargs
    assert kwargs["search_kwargs"]["k"] == 60


def test_ask_reports_title_boost_filter_when_enabled():
    """title_boost must appear in filters, mirroring bm25/hyde reporting."""
    doc = Document(page_content="x", metadata={"title": "T", "url": "u"})
    bot = _bare_chatbot(bm25_index=MagicMock())
    bot.config = MagicMock(top_n_after_rerank=15, title_boost_enabled=True)
    bot.reranker = None
    bot.hyde_llm = None
    bot.available_modules = ["M"]
    holder = [doc]
    chain = MagicMock()
    chain.invoke.return_value = "answer"
    bot._create_chain = MagicMock(return_value=(chain, MagicMock(), holder))

    from core.rag_chatbot import DocumentationChatbot
    result = DocumentationChatbot.ask(bot, "q")

    assert result["filters"]["title_boost"] is True


def test_ask_title_boost_false_when_config_disabled():
    doc = Document(page_content="x", metadata={"title": "T", "url": "u"})
    bot = _bare_chatbot(bm25_index=MagicMock())
    bot.config = MagicMock(top_n_after_rerank=15, title_boost_enabled=False)
    bot.reranker = None
    bot.hyde_llm = None
    bot.available_modules = ["M"]
    holder = [doc]
    chain = MagicMock()
    chain.invoke.return_value = "answer"
    bot._create_chain = MagicMock(return_value=(chain, MagicMock(), holder))

    from core.rag_chatbot import DocumentationChatbot
    result = DocumentationChatbot.ask(bot, "q")

    assert result["filters"]["title_boost"] is False


def test_ask_title_boost_false_when_no_bm25_index_even_if_config_true():
    """The title index lives inside BM25Index — no index loaded, no title channel."""
    doc = Document(page_content="x", metadata={"title": "T", "url": "u"})
    bot = _bare_chatbot(bm25_index=None)
    bot.config = MagicMock(top_n_after_rerank=15, title_boost_enabled=True)
    bot.reranker = None
    bot.hyde_llm = None
    bot.available_modules = ["M"]
    holder = [doc]
    chain = MagicMock()
    chain.invoke.return_value = "answer"
    bot._create_chain = MagicMock(return_value=(chain, MagicMock(), holder))

    from core.rag_chatbot import DocumentationChatbot
    result = DocumentationChatbot.ask(bot, "q")

    assert result["filters"]["title_boost"] is False


def test_ask_title_boost_runtime_override_can_disable():
    """The UI can turn title boost OFF even when config enabled it at startup."""
    doc = Document(page_content="x", metadata={"title": "T", "url": "u"})
    bot = _bare_chatbot(bm25_index=MagicMock())
    bot.config = MagicMock(top_n_after_rerank=15, title_boost_enabled=True)
    bot.reranker = None
    bot.hyde_llm = None
    bot.available_modules = ["M"]
    holder = [doc]
    chain = MagicMock()
    chain.invoke.return_value = "answer"
    bot._create_chain = MagicMock(return_value=(chain, MagicMock(), holder))

    from core.rag_chatbot import DocumentationChatbot
    result = DocumentationChatbot.ask(bot, "q", title_boost_enabled=False)

    assert result["filters"]["title_boost"] is False


def test_response_styles_only_declare_temperature():
    """Presets must not declare keys the UI ignores (k/deep_dive were dead config)."""
    from core.config import ChatbotConfig
    for name, preset in ChatbotConfig.RESPONSE_STYLES.items():
        assert set(preset) == {"temperature"}, f"{name} has stale preset keys"


def test_config_default_style_is_not_a_preset():
    """The 'use config.temperature' sentinel must fall through to no override."""
    from core.config import ChatbotConfig
    assert ChatbotConfig.CONFIG_DEFAULT_STYLE not in ChatbotConfig.RESPONSE_STYLES
    assert ChatbotConfig.RESPONSE_STYLES.get(ChatbotConfig.CONFIG_DEFAULT_STYLE, {}).get("temperature") is None


def test_format_answer_warns_when_not_grounded():
    """grounded=False (agentic answered without reading a page) must be visible."""
    from ui.web import WebUI
    ui = WebUI(MagicMock())
    out = ui._format_answer_markdown({
        "answer": "some answer", "sources": [],
        "filters": {"mode": "agentic", "steps_used": 2, "grounded": False},
        "error": None,
    })
    assert "Warning" in out
    assert "without reading any documentation page" in out


def test_format_answer_no_warning_when_grounded():
    from ui.web import WebUI
    ui = WebUI(MagicMock())
    out = ui._format_answer_markdown({
        "answer": "some answer", "sources": [],
        "filters": {"mode": "agentic", "steps_used": 2, "grounded": True},
        "error": None,
    })
    assert "Warning" not in out
    assert "Agent steps used: 2" in out


def test_format_answer_reports_deep_dive_bypass():
    """Deep dive must announce which retrieval stages it silently skipped."""
    from ui.web import WebUI
    ui = WebUI(MagicMock())
    out = ui._format_answer_markdown({
        "answer": "a", "sources": [],
        "filters": {"mode": "rag", "deep_dive": True,
                    "bypassed_by_deep_dive": ["reranker", "hyde", "bm25"]},
        "error": None,
    })
    assert "skipped" in out
    assert "reranking" in out and "HyDE" in out and "BM25" in out


def test_format_answer_reports_title_boost_bypass():
    """Deep dive skipping the title channel must be visible too."""
    from ui.web import WebUI
    ui = WebUI(MagicMock())
    out = ui._format_answer_markdown({
        "answer": "a", "sources": [],
        "filters": {"mode": "rag", "deep_dive": True,
                    "bypassed_by_deep_dive": ["title_boost"]},
        "error": None,
    })
    assert "skipped" in out
    assert "title" in out.lower()


def test_format_answer_reports_active_retrieval_stages():
    from ui.web import WebUI
    ui = WebUI(MagicMock())
    out = ui._format_answer_markdown({
        "answer": "a", "sources": [],
        "filters": {"mode": "rag", "bm25": True, "hyde": False, "reranker": True},
        "error": None,
    })
    assert "BM25 hybrid" in out
    assert "reranker" in out
    assert "HyDE" not in out


def test_format_answer_reports_title_boost_stage():
    from ui.web import WebUI
    ui = WebUI(MagicMock())
    out = ui._format_answer_markdown({
        "answer": "a", "sources": [],
        "filters": {"mode": "rag", "bm25": False, "hyde": False, "reranker": False, "title_boost": True},
        "error": None,
    })
    assert "title" in out.lower()


def test_emit_json_writes_single_parseable_document():
    """--json-output must put exactly one JSON doc on the stream, nothing else."""
    import io, json
    from chatbot import _emit_json
    buf = io.StringIO()
    _emit_json({
        "answer": "an answer", "error": None, "filters": {"mode": "rag", "bm25": True},
        "sources": [{"title": "T", "module": "M", "doc_category": "dev",
                     "doc_type": "d", "url": "u", "content": "short preview...",
                     "full_content": "the whole chunk"}],
    }, buf)
    parsed = json.loads(buf.getvalue())          # strict: parses the entire buffer
    assert parsed["answer"] == "an answer"
    assert parsed["filters"]["bm25"] is True
    assert len(parsed["sources"]) == 1


def test_emit_json_prefers_full_content_over_preview():
    """Groundedness judging needs the untruncated chunk, not the 200-char preview."""
    import io, json
    from chatbot import _emit_json
    buf = io.StringIO()
    _emit_json({
        "answer": "a", "error": None, "filters": {},
        "sources": [{"content": "trunc...", "full_content": "the complete chunk text"}],
    }, buf)
    assert json.loads(buf.getvalue())["sources"][0]["content"] == "the complete chunk text"


def test_emit_json_falls_back_to_content_for_agentic_sources():
    """Agentic-mode sources carry no chunk text; emitting must not crash or drop them."""
    import io, json
    from chatbot import _emit_json
    buf = io.StringIO()
    _emit_json({
        "answer": "a", "error": None, "filters": {"mode": "agentic", "grounded": True},
        "sources": [{"title": "T", "module": "M", "doc_category": "dev"}],
    }, buf)
    src = json.loads(buf.getvalue())["sources"][0]
    assert src["title"] == "T"
    assert src["content"] is None
    assert src["url"] is None


def test_emit_json_omits_unexpected_keys():
    """Only whitelisted fields are emitted, so new result keys can't leak to stdout."""
    import io, json
    from chatbot import _emit_json
    buf = io.StringIO()
    _emit_json({
        "answer": "a", "error": None, "filters": {}, "sources": [],
        "internal_secret": "must not appear",
    }, buf)
    out = buf.getvalue()
    assert "must not appear" not in out
    assert sorted(json.loads(out)) == ["answer", "error", "filters", "sources"]


def test_ask_sources_include_untruncated_full_content():
    """rag_chatbot.ask() keeps 'content' as a preview but adds the full chunk."""
    long_text = "x" * 500
    doc = Document(page_content=long_text, metadata={"title": "T", "url": "u"})

    bot = _bare_chatbot()
    bot.config = MagicMock(top_n_after_rerank=15)
    bot.reranker = None
    bot.hyde_llm = None
    bot.available_modules = ["M"]

    holder = [doc]
    chain = MagicMock()
    chain.invoke.return_value = "the answer"
    bot._create_chain = MagicMock(return_value=(chain, MagicMock(), holder))

    from core.rag_chatbot import DocumentationChatbot
    result = DocumentationChatbot.ask(bot, "q")

    src = result["sources"][0]
    assert src["content"].endswith("...") and len(src["content"]) == 203
    assert src["full_content"] == long_text


def test_webui_accepts_agentic_chatbot():
    """WebUI stores agentic_chatbot when provided."""
    from ui.web import WebUI
    rag = MagicMock()
    agentic = MagicMock()
    ui = WebUI(rag, agentic_chatbot=agentic)
    assert ui.agentic_chatbot is agentic


def test_webui_agentic_chatbot_defaults_to_none():
    """WebUI.agentic_chatbot is None when not provided."""
    from ui.web import WebUI
    rag = MagicMock()
    ui = WebUI(rag)
    assert ui.agentic_chatbot is None


def test_handle_message_routes_to_agentic(tmp_path):
    """_handle_message calls agentic_chatbot.ask when mode is Agentic."""
    from ui.web import WebUI
    rag = MagicMock()
    agentic = MagicMock()
    agentic.ask.return_value = {
        "answer": "agentic answer",
        "sources": [],
        "filters": {"mode": "agentic", "steps_used": 3},
        "error": None,
    }
    ui = WebUI(rag, agentic_chatbot=agentic)
    result = ui._handle_message(
        "question", [],
        mode="Agentic",
        module_filter="All", doc_type_filter="All",
        response_style="Precise (Recommended)", deep_dive=False,
        search_depth=40, reranker_enabled=True, top_n=15, hyde_enabled=False,
        bm25_enabled=False, answer_length=2000,
        max_chars_per_page=8000, max_steps=6,
    )
    agentic.ask.assert_called_once_with(
        "question",
        max_steps=6,
        max_tokens=2000,
    )
    rag.ask.assert_not_called()
    assert "agentic answer" in result


def test_handle_message_forwards_bm25_toggle():
    """The BM25 checkbox must reach DocumentationChatbot.ask()."""
    from ui.web import WebUI
    rag = MagicMock()
    rag.ask.return_value = {"answer": "a", "sources": [], "filters": {}, "error": None}
    ui = WebUI(rag)
    ui._handle_message(
        "question", [],
        mode="RAG",
        module_filter="All", doc_type_filter="All",
        response_style="Precise (Recommended)", deep_dive=False,
        search_depth=40, reranker_enabled=True, top_n=15, hyde_enabled=True,
        bm25_enabled=True, answer_length=2000,
        max_chars_per_page=8000, max_steps=6,
    )
    assert rag.ask.call_args.kwargs["bm25_enabled"] is True


def test_handle_message_config_default_style_sends_no_temperature():
    """'Config default' style must pass temperature=None so config.temperature applies."""
    from ui.web import WebUI
    from core.config import ChatbotConfig
    rag = MagicMock()
    rag.ask.return_value = {"answer": "a", "sources": [], "filters": {}, "error": None}
    ui = WebUI(rag)
    ui._handle_message(
        "question", [],
        mode="RAG",
        module_filter="All", doc_type_filter="All",
        response_style=ChatbotConfig.CONFIG_DEFAULT_STYLE, deep_dive=False,
        search_depth=40, reranker_enabled=True, top_n=15, hyde_enabled=False,
        bm25_enabled=False, answer_length=2000,
        max_chars_per_page=8000, max_steps=6,
    )
    assert rag.ask.call_args.kwargs["temperature"] is None


# ---------------------------------------------------------------------------
# Inherited-member deduplication (task #89)
#
# Doxygen's INLINE_INHERITED_MEMB copies every inherited member's documentation
# verbatim onto every subclass page. All copies — the declaring class's own copy
# included — share one Doxygen anchor id, so anchor_id is the dedup key; section
# chunks carry no anchor and fall back to a content hash.
# ---------------------------------------------------------------------------

def _memitem(page: str, anchor: str, hierarchy: str, content: str = "inherited doc"):
    url = f"https://docs.example.org/SHAPER/{page}#{anchor}"
    return Document(
        page_content=content,
        metadata={
            "url": url,
            "anchor_id": anchor,
            "hierarchy": hierarchy,
            "section_id": url,
            "chunk_position": "1/1",
        },
    )


def _rerank_bot(scores=None, bm25_index=None, vectorstore=None):
    """Chatbot stub whose reranker scores docs in the order they are given."""
    bot = _bare_chatbot(bm25_index=bm25_index, vectorstore=vectorstore)
    bot.config = MagicMock(top_n_after_rerank=15, expansion_char_budget=60000)
    bot.reranker = MagicMock()
    if scores is None:
        bot.reranker.predict = lambda pairs: [float(len(pairs) - i) for i in range(len(pairs))]
    else:
        bot.reranker.predict = lambda pairs: scores
    return bot


def test_rerank_collapses_inherited_copies_sharing_an_anchor():
    """15 subclass copies of one inherited member must not fill the result set."""
    anchor = "a4e26d803cc4c58a9342279512e01be6d"
    docs = [
        _memitem(f"classSub{i}.html", anchor, "ModelAPI_Feature::lastResult")
        for i in range(15)
    ]
    docs.append(_memitem("classOther.html", "bdifferent", "Other::thing", "different doc"))

    bot = _rerank_bot()
    result = bot._select_context("q", docs)

    assert len(result) == 2
    assert {d.metadata["anchor_id"] for d in result} == {anchor, "bdifferent"}


def test_rerank_prefers_the_declaring_class_copy_when_collapsing():
    """The survivor should cite classModelAPI__Feature.html, not a random subclass."""
    anchor = "a4e26d803cc4c58a9342279512e01be6d"
    hierarchy = "std::shared_ptr< ModelAPI_Result > ModelAPI_Feature::lastResult"
    docs = [
        _memitem("classSketchPlugin__ConstraintRigid.html", anchor, hierarchy),
        _memitem("classFeaturesPlugin__Rotation.html", anchor, hierarchy),
        # declaring class ranked last by the reranker — it must still win
        _memitem("classModelAPI__Feature.html", anchor, hierarchy),
    ]

    bot = _rerank_bot()
    result = bot._select_context("q", docs)

    assert len(result) == 1
    assert "classModelAPI__Feature.html" in result[0].metadata["url"]


def test_rerank_falls_back_to_retrieval_order_when_declaring_page_absent():
    """Copies in a group are byte-identical, so reranker scores tie; keep the best-retrieved."""
    anchor = "a4e26d803cc4c58a9342279512e01be6d"
    hierarchy = "void ModelAPI_Entity::emptyFunction"
    docs = [
        _memitem("classSketchPlugin__Circle.html", anchor, hierarchy),
        _memitem("classBuildPlugin__Face.html", anchor, hierarchy),
    ]

    bot = _rerank_bot()
    result = bot._select_context("q", docs)

    assert len(result) == 1
    assert "classSketchPlugin__Circle.html" in result[0].metadata["url"]


def test_rerank_deduplicates_anchorless_chunks_by_content():
    """Section chunks carry no anchor_id; identical text must still collapse."""
    def section(page, text):
        url = f"https://docs.example.org/SHAPER/{page}"
        return Document(
            page_content=text,
            metadata={"url": url, "section_id": url, "chunk_position": "1/1"},
        )

    docs = [section("a.html", "same text"), section("b.html", "same text"),
            section("c.html", "other text")]

    bot = _rerank_bot()
    result = bot._select_context("q", docs)

    assert len(result) == 2
    assert {d.page_content for d in result} == {"same text", "other text"}


def test_rerank_keeps_distinct_symbols():
    docs = [_memitem(f"classA.html", f"anchor{i}", f"A::m{i}", f"doc {i}") for i in range(5)]

    bot = _rerank_bot()
    result = bot._select_context("q", docs)

    assert len(result) == 5


def test_dedup_applies_when_reranker_is_disabled():
    """Duplicates flood the context regardless of reranking, so dedup runs first."""
    anchor = "a4e26d803cc4c58a9342279512e01be6d"
    docs = [
        _memitem("classModelAPI__Feature.html", anchor, "ModelAPI_Feature::lastResult"),
        _memitem("classSub.html", anchor, "ModelAPI_Feature::lastResult"),
        _memitem("classOther.html", "bdifferent", "Other::thing", "different doc"),
    ]

    bot = _rerank_bot()
    result = bot._select_context("q", docs, reranker_enabled=False)

    assert len(result) == 2
    assert "classModelAPI__Feature.html" in result[0].metadata["url"]


def test_dedup_applies_when_no_reranker_is_configured():
    anchor = "a4e26d803cc4c58a9342279512e01be6d"
    docs = [
        _memitem("classModelAPI__Feature.html", anchor, "ModelAPI_Feature::lastResult"),
        _memitem("classSub.html", anchor, "ModelAPI_Feature::lastResult"),
    ]

    bot = _rerank_bot()
    bot.reranker = None
    result = bot._select_context("q", docs)

    assert len(result) == 1


# ---------------------------------------------------------------------------
# Full-section reconstruction from the corpus rows (#107)
#
# A page-level class summary larger than the chunk size is split into many
# chunks that all share one section_id, so section dedup keeps exactly one of
# them, and the repair mechanism — expansion to metadata['section_text'] — is
# capped at 5,000 chars by the extractor. For 51% of class pages the model
# therefore sees only the head of the summary and answers as if that were the
# whole API. The chatbot already holds every chunk in memory for BM25, so the
# section can be rebuilt from those rows instead, uncapped and with no
# re-extraction. Fragments overlap by the chunker's overlap window and each
# summary fragment repeats the page title, so both must be removed on the join.
# ---------------------------------------------------------------------------

def _corpus_rows(section_id, title, bodies):
    """JSONL-shaped rows for one section, one per fragment."""
    total = len(bodies)
    return [
        {
            "title": title,
            "content": f"{title}\n\n{body}",
            "url": section_id.split("#")[0],
            "metadata": {
                "section_id": section_id,
                "chunk_position": f"{i + 1}/{total}",
                "section_text": "capped",
            },
        }
        for i, body in enumerate(bodies)
    ]


class _FakeCorpus:
    """Stands in for BM25Index — only .rows is needed to rebuild a section."""

    def __init__(self, rows):
        self.rows = rows


def test_full_section_text_joins_fragments_stripping_the_chunker_overlap():
    sid = "https://docs.example.org/classA.html#__summary"
    rows = _corpus_rows(sid, "A Class Reference",
                        ["alpha beta", "beta gamma", "gamma delta"])

    bot = _bare_chatbot(bm25_index=_FakeCorpus(rows))

    assert bot._full_section_text(sid) == "A Class Reference\n\nalpha beta gamma delta"


def test_full_section_text_orders_fragments_by_chunk_position():
    """Corpus order is not guaranteed; 10/11 must not sort before 2/11."""
    sid = "https://docs.example.org/classA.html#__summary"
    rows = _corpus_rows(sid, "A", ["one ", "two ", "three "] + [f"{i} " for i in range(4, 12)])
    shuffled = list(reversed(rows))

    bot = _bare_chatbot(bm25_index=_FakeCorpus(shuffled))

    assert bot._full_section_text(sid) == "A\n\none two three 4 5 6 7 8 9 10 11"


def test_full_section_text_returns_empty_for_an_unknown_section():
    bot = _bare_chatbot(bm25_index=_FakeCorpus(_corpus_rows("s1", "A", ["x"])))

    assert bot._full_section_text("https://docs.example.org/other.html#__summary") == ""


def test_full_section_text_returns_empty_when_the_corpus_file_is_missing():
    """No BM25 index and no JSONL on disk: expansion degrades, never raises."""
    bot = _bare_chatbot(bm25_index=None)

    assert bot._full_section_text("s1") == ""


def test_rerank_expands_a_summary_past_the_5000_char_cap():
    """The whole summary must reach the LLM, not the first 5,000 chars of it."""
    sid = "https://docs.example.org/classModelAPI__Feature.html#__summary"
    bodies = [f"method{i}() does thing {i}. " * 40 for i in range(11)]
    rows = _corpus_rows(sid, "ModelAPI_Feature Class Reference", bodies)

    doc = Document(
        page_content=rows[0]["content"],
        metadata={"url": sid.split("#")[0], "section_id": sid, "chunk_position": "1/11",
                  "section_text": "TRUNCATED HEAD"},
    )

    bot = _rerank_bot(bm25_index=_FakeCorpus(rows))
    result = bot._select_context("q", [doc])

    assert len(result) == 1
    assert len(result[0].page_content) > 5000
    assert "method10()" in result[0].page_content


def test_expand_sections_returns_reconstructed_section_text_past_the_cap():
    """Public wrapper used by agentic search — must reconstruct, not use the cap."""
    sid = "https://docs.example.org/classModelAPI__Feature.html#__summary"
    bodies = [f"method{i}() does thing {i}. " * 40 for i in range(11)]
    rows = _corpus_rows(sid, "ModelAPI_Feature Class Reference", bodies)
    doc = Document(
        page_content=rows[0]["content"],
        metadata={"url": sid.split("#")[0], "section_id": sid, "chunk_position": "1/11",
                  "section_text": "TRUNCATED HEAD"},
    )

    bot = _rerank_bot(bm25_index=_FakeCorpus(rows))
    result = bot.expand_sections("q", [doc], top_n=5, char_budget=50000)

    assert len(result) == 1
    assert len(result[0].page_content) > 5000
    assert "method10()" in result[0].page_content


def test_expand_sections_caps_at_top_n():
    docs = []
    rows = []
    for i in range(4):
        sid = f"https://docs.example.org/page{i}.html#__summary"
        rows += _corpus_rows(sid, f"Page {i}", [f"body{i}"])
        docs.append(Document(
            page_content=f"head{i}",
            metadata={"url": sid.split("#")[0], "section_id": sid,
                      "chunk_position": "1/1", "section_text": f"short{i}"},
        ))

    bot = _rerank_bot(bm25_index=_FakeCorpus(rows))
    result = bot.expand_sections("q", docs, top_n=2, char_budget=50000)

    assert len(result) == 2


def test_expand_sections_returns_the_whole_small_page_not_just_the_matched_section():
    """#157: on a small cohesive page the matched section is swapped for the
    whole page, so a multi-part answer keeps its other half."""
    page = "https://docs.example.org/Circle.html"
    intro, matched = page + "#__intro", page + "#by-three-points"
    rows = (
        _corpus_rows(intro, "Circle", ["There are 2 algorithms: by center, by three points."])
        + _corpus_rows(matched, "Circle", ["Selecting a segment creates a Tangent constraint."])
    )
    doc = Document(
        page_content="Selecting a segment creates a Tangent constraint.",
        metadata={"url": page, "section_id": matched, "chunk_position": "1/1",
                  "section_text": "capped"},
    )

    bot = _rerank_bot(bm25_index=_FakeCorpus(rows))
    result = bot.expand_sections("q", [doc], top_n=5, char_budget=50000)

    assert len(result) == 1
    assert "There are 2 algorithms" in result[0].page_content   # sibling section
    assert "Tangent constraint" in result[0].page_content


def test_expand_sections_emits_a_small_page_once_across_sibling_sections():
    page = "https://docs.example.org/Circle.html"
    a, b = page + "#__intro", page + "#by-three-points"
    rows = _corpus_rows(a, "Circle", ["Intro text."]) + _corpus_rows(b, "Circle", ["Body text."])
    docs = [
        Document(page_content="Intro text.",
                 metadata={"url": page, "section_id": a, "chunk_position": "1/1", "section_text": "x"}),
        Document(page_content="Body text.",
                 metadata={"url": page, "section_id": b, "chunk_position": "1/1", "section_text": "y"}),
    ]

    bot = _rerank_bot(bm25_index=_FakeCorpus(rows))
    result = bot.expand_sections("q", docs, top_n=5, char_budget=50000)

    assert len(result) == 1


def test_expand_sections_keeps_large_pages_section_level():
    """A page whose whole text exceeds _SMALL_PAGE_CHARS still returns just the
    matched section, not the entire page."""
    page = "https://docs.example.org/classBig.html"
    wanted, other = page + "#execute", page + "#other"
    rows = (
        _corpus_rows(wanted, "Big", ["execute() runs the feature."])
        + _corpus_rows(other, "Big", ["filler. " * 2000])   # ~16k chars — page is large
    )
    doc = Document(
        page_content="execute() runs the feature.",
        metadata={"url": page, "section_id": wanted, "chunk_position": "1/1",
                  "section_text": "capped"},
    )

    bot = _rerank_bot(bm25_index=_FakeCorpus(rows))
    result = bot.expand_sections("q", [doc], top_n=5, char_budget=50000)

    assert len(result) == 1
    assert result[0].page_content == "Big\n\nexecute() runs the feature."
    assert "filler." not in result[0].page_content


def test_rerank_falls_back_to_section_text_when_the_section_is_not_in_the_corpus():
    """Old ChromaDB indexes and bm25-disabled runs must keep working unchanged."""
    doc = Document(
        page_content="head",
        metadata={"url": "https://docs.example.org/a.html", "section_id": "s1",
                  "chunk_position": "1/2", "section_text": "the capped section text"},
    )

    bot = _rerank_bot(bm25_index=None)
    result = bot._select_context("q", [doc])

    assert result[0].page_content == "the capped section text"


def test_rerank_stops_expanding_once_the_char_budget_is_spent():
    """A 54k-char section must not be able to blow the context window open."""
    rows = []
    docs = []
    for i in range(3):
        sid = f"https://docs.example.org/page{i}.html#__summary"
        rows += _corpus_rows(sid, f"Page {i}", [f"body{i} " * 500])
        docs.append(Document(
            page_content=f"head{i}",
            metadata={"url": sid.split("#")[0], "section_id": sid,
                      "chunk_position": "1/1", "section_text": f"short{i}"},
        ))

    bot = _rerank_bot(bm25_index=_FakeCorpus(rows))
    bot.config = MagicMock(top_n_after_rerank=15, expansion_char_budget=4000)
    result = bot._select_context("q", docs)

    assert len(result) == 3
    assert len(result[0].page_content) > 1000        # first one expanded
    assert result[2].page_content == "short2"        # budget spent, falls back


# ---------------------------------------------------------------------------
# Section reconstruction must not depend on BM25 (#107, option 1)
#
# Expansion reads the corpus, not metadata: the extractor no longer duplicates
# section_text into every chunk. The corpus is the same JSONL the BM25 index is
# built from, but expansion is a retrieval-independent concern — a run with
# bm25_enabled=False still has to expand its survivors — so the rows are loaded
# from the configured path when no BM25 index is in memory to borrow them from.
# ---------------------------------------------------------------------------

def test_full_section_text_loads_the_corpus_when_bm25_is_disabled():
    sid = "https://docs.example.org/classA.html#__summary"
    vs = _fake_vectorstore_from_rows(_corpus_rows(sid, "A", ["alpha beta", "beta gamma"]))

    bot = _bare_chatbot(bm25_index=None, vectorstore=vs)

    assert bot._full_section_text(sid) == "A\n\nalpha beta gamma"


def test_full_section_text_prefers_the_loaded_bm25_rows_over_rereading_chroma():
    """The BM25 index already holds the corpus; don't re-read Chroma a second time."""
    sid = "https://docs.example.org/classA.html#__summary"
    vs = _fake_vectorstore_from_rows(_corpus_rows(sid, "A", ["from chroma"]))
    in_memory = _FakeCorpus(_corpus_rows(sid, "A", ["from memory"]))

    bot = _bare_chatbot(bm25_index=in_memory, vectorstore=vs)

    assert bot._full_section_text(sid) == "A\n\nfrom memory"


def test_rerank_expands_from_the_corpus_with_bm25_disabled():
    """The end of the chain that broke when section_text left the metadata."""
    sid = "https://docs.example.org/classA.html#__summary"
    vs = _fake_vectorstore_from_rows(_corpus_rows(sid, "A", ["alpha beta", "beta gamma"]))
    doc = Document(page_content="A\n\nalpha beta",
                   metadata={"url": sid.split("#")[0], "section_id": sid, "chunk_position": "1/2"})

    bot = _rerank_bot(bm25_index=None, vectorstore=vs)
    result = bot._select_context("q", [doc])

    assert result[0].page_content == "A\n\nalpha beta gamma"


def test_rerank_leaves_docs_unchanged_when_no_corpus_and_no_section_text():
    """Post-#107 corpora carry no metadata copy; a missing corpus must not raise."""
    doc = Document(page_content="just the chunk",
                   metadata={"url": "https://docs.example.org/a.html", "section_id": "s1",
                             "chunk_position": "1/2"})

    bot = _rerank_bot(bm25_index=None)
    result = bot._select_context("q", [doc])

    assert result[0].page_content == "just the chunk"


# ---------------------------------------------------------------------------
# Reranker-off path keeps the same downstream shape (#106)
#
# `_select_context` used to return straight after symbol dedup when the
# cross-encoder was off, which silently switched off three unrelated things:
# the one-chunk-per-section pick, the top_n cap and parent-section expansion.
# "Reranker off" therefore meant "whole 40-doc pool, unexpanded, with duplicate
# fragments of the same section" — three changes at once, so the obvious
# experiment (is the cross-encoder worth ~80% of wall clock?) could not be
# attributed. Only the ORDERING depends on the reranker; with it off, the
# incoming RRF fusion order is the ordering.
# ---------------------------------------------------------------------------

def _fragment(page: str, anchor: str, position: str, content: str):
    """Two chunks of one section: distinct anchors, one shared section_id."""
    url = f"https://docs.example.org/SHAPER/{page}"
    return Document(
        page_content=content,
        metadata={
            "url": f"{url}#{anchor}",
            "anchor_id": anchor,
            "hierarchy": "",
            "section_id": f"{url}#__summary",
            "chunk_position": position,
        },
    )


def test_reranker_off_keeps_one_representative_per_section():
    docs = [
        _fragment("classA.html", "a1", "1/2", "first half"),
        _fragment("classA.html", "a2", "2/2", "second half"),
        _fragment("classB.html", "b1", "1/1", "other page"),
    ]

    bot = _rerank_bot()
    result = bot._select_context("q", docs, reranker_enabled=False)

    assert len(result) == 2
    assert [d.metadata["anchor_id"] for d in result] == ["a1", "b1"]


def test_reranker_off_applies_the_top_n_cap():
    docs = [_memitem(f"class{i}.html", f"anchor{i}", f"C{i}::m", f"doc {i}")
            for i in range(20)]

    bot = _rerank_bot()
    result = bot._select_context("q", docs, reranker_enabled=False, top_n=5)

    assert len(result) == 5


def test_reranker_off_falls_back_to_the_configured_top_n():
    docs = [_memitem(f"class{i}.html", f"anchor{i}", f"C{i}::m", f"doc {i}")
            for i in range(20)]

    bot = _rerank_bot()
    result = bot._select_context("q", docs, reranker_enabled=False)

    assert len(result) == 15


def test_reranker_off_expands_survivors_to_the_full_section():
    sid = "https://docs.example.org/classA.html#__summary"
    rows = _corpus_rows(sid, "A Class Reference", ["alpha beta", "beta gamma"])
    doc = Document(page_content="A Class Reference\n\nalpha beta",
                   metadata={"url": sid.split("#")[0], "section_id": sid,
                             "chunk_position": "1/2"})

    bot = _rerank_bot(bm25_index=_FakeCorpus(rows))
    result = bot._select_context("q", [doc], reranker_enabled=False)

    assert result[0].page_content == "A Class Reference\n\nalpha beta gamma"


def test_reranker_off_preserves_the_incoming_fusion_order():
    """With no cross-encoder the RRF rank is the ordering; nothing may resort it."""
    docs = [_memitem(f"class{i}.html", f"anchor{i}", f"C{i}::m", f"doc {i}")
            for i in range(5)]

    bot = _rerank_bot()
    result = bot._select_context("q", docs, reranker_enabled=False)

    assert [d.page_content for d in result] == [f"doc {i}" for i in range(5)]


def test_no_reranker_configured_takes_the_same_path_as_the_toggle():
    docs = [
        _fragment("classA.html", "a1", "1/2", "first half"),
        _fragment("classA.html", "a2", "2/2", "second half"),
    ]

    bot = _rerank_bot()
    bot.reranker = None
    result = bot._select_context("q", docs)

    assert len(result) == 1
    assert result[0].metadata["anchor_id"] == "a1"


def test_sum_usage_metadata_aggregates_across_models():
    from core.rag_chatbot import _sum_usage_metadata

    usage = {
        "gpt-main": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        "gpt-hyde": {"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
    }
    assert _sum_usage_metadata(usage) == {
        "input_tokens": 130, "output_tokens": 30, "total_tokens": 160,
    }


def test_sum_usage_metadata_returns_none_when_empty():
    from core.rag_chatbot import _sum_usage_metadata
    assert _sum_usage_metadata({}) is None


def test_ask_reports_token_usage_none_when_no_llm_usage_recorded():
    """A MagicMock chain never drives the real UsageMetadataCallbackHandler,
    so token_usage must come back None rather than KeyError/crash."""
    bot = _bare_chatbot()
    bot.config = MagicMock(top_n_after_rerank=15, title_boost_enabled=False)
    bot.reranker = None
    bot.hyde_llm = None
    bot.bm25_index = None
    bot.available_modules = ["M"]

    chain = MagicMock()
    chain.invoke.return_value = "the answer"
    bot._create_chain = MagicMock(return_value=(chain, MagicMock(), []))

    from core.rag_chatbot import DocumentationChatbot
    result = DocumentationChatbot.ask(bot, "q")

    assert result["filters"]["token_usage"] is None


def test_ask_passes_usage_callback_into_create_chain_and_chain_invoke():
    bot = _bare_chatbot()
    bot.config = MagicMock(top_n_after_rerank=15, title_boost_enabled=False)
    bot.reranker = None
    bot.hyde_llm = None
    bot.bm25_index = None
    bot.available_modules = ["M"]

    chain = MagicMock()
    chain.invoke.return_value = "the answer"
    bot._create_chain = MagicMock(return_value=(chain, MagicMock(), []))

    from core.rag_chatbot import DocumentationChatbot
    DocumentationChatbot.ask(bot, "q")

    _, create_chain_kwargs = bot._create_chain.call_args
    invoke_args, invoke_kwargs = chain.invoke.call_args

    assert "usage_callback" in create_chain_kwargs
    passed_callback = create_chain_kwargs["usage_callback"]
    assert invoke_kwargs["config"]["callbacks"] == [passed_callback]


def test_ask_reports_the_context_size_it_actually_sent():
    """Pool size and expansion both move context size; the payload must record it."""
    docs = [Document(page_content="x" * 100, metadata={"title": "T", "url": "u"}),
            Document(page_content="y" * 50, metadata={"title": "T2", "url": "u2"})]

    bot = _bare_chatbot()
    bot.config = MagicMock(top_n_after_rerank=15, title_boost_enabled=False)
    bot.reranker = None
    bot.hyde_llm = None
    bot.bm25_index = None
    bot.available_modules = ["M"]

    chain = MagicMock()
    chain.invoke.return_value = "the answer"
    bot._create_chain = MagicMock(return_value=(chain, MagicMock(), list(docs)))

    from core.rag_chatbot import DocumentationChatbot
    result = DocumentationChatbot.ask(bot, "q")

    assert result["filters"]["context_docs"] == 2
    assert result["filters"]["context_chars"] == 150


def test_format_answer_reports_the_context_size():
    """Retrieval toggles move context size invisibly; the UI should say what it sent."""
    from ui.web import WebUI
    ui = WebUI(MagicMock())
    out = ui._format_answer_markdown({
        "answer": "a", "sources": [],
        "filters": {"mode": "rag", "reranker": False, "context_docs": 12,
                    "context_chars": 48000},
        "error": None,
    })
    assert "12" in out and "48,000" in out


def test_terminal_print_answer_reports_the_context_size(capsys):
    """CLI parity with the web UI — same number, same trigger."""
    from ui.terminal import TerminalUI
    ui = TerminalUI(MagicMock())
    ui._print_answer({
        "answer": "a", "sources": [],
        "filters": {"mode": "rag", "reranker": False, "context_docs": 12,
                    "context_chars": 48000},
        "error": None,
    })
    out = capsys.readouterr().out
    assert "12" in out and "48,000" in out


# --- Late-interaction reranker (task #72) ---

def test_reranker_config_rejects_unknown_type():
    from core.config import RerankerConfig
    with pytest.raises(ValueError, match="late_interaction"):
        RerankerConfig(model="fake-model", type="something_else")


def test_reranker_config_defaults_to_late_interaction():
    from core.config import RerankerConfig
    assert RerankerConfig().type == "late_interaction"


def test_load_reranker_uses_cross_encoder_when_configured():
    from core.rag_chatbot import DocumentationChatbot
    from core.config import RerankerConfig

    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(reranker=RerankerConfig(model="fake-cross-encoder", type="cross_encoder"))

    with patch("sentence_transformers.CrossEncoder") as mock_ce:
        bot._load_reranker()
        mock_ce.assert_called_once_with("fake-cross-encoder")


def test_load_reranker_loads_multi_vector_encoder_for_late_interaction():
    from core.rag_chatbot import DocumentationChatbot
    from core.config import RerankerConfig

    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(
        reranker=RerankerConfig(model="fake-colbert", type="late_interaction")
    )

    with patch("sentence_transformers.MultiVectorEncoder") as mock_mve:
        bot._load_reranker()
        mock_mve.assert_called_once_with("fake-colbert")


def test_load_reranker_raises_clear_error_when_multi_vector_encoder_missing(monkeypatch):
    """Pre-v6.0 sentence-transformers lacks MultiVectorEncoder — fail with a clear message."""
    from core.rag_chatbot import DocumentationChatbot
    from core.config import RerankerConfig
    import sentence_transformers

    monkeypatch.delattr(sentence_transformers, "MultiVectorEncoder", raising=False)

    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(
        reranker=RerankerConfig(model="fake-colbert", type="late_interaction")
    )

    with pytest.raises(ImportError, match="sentence-transformers >= 6.0"):
        bot._load_reranker()


def test_score_against_query_late_interaction_scores_by_maxsim():
    from core.rag_chatbot import DocumentationChatbot
    from core.config import RerankerConfig

    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(reranker=RerankerConfig(model="fake-colbert", type="late_interaction"))
    docs = [Document(page_content=f"doc {i}") for i in range(3)]

    bot.reranker = MagicMock()
    bot.reranker.encode_query = lambda queries: "query_emb"
    bot.reranker.encode_document = lambda texts: "doc_embs"
    # Middle doc scores highest, first doc lowest.
    bot.reranker.similarity = lambda q, d: [[0.1, 0.9, 0.5]]

    scores = bot.score_against_query("q", docs)

    assert list(scores) == [0.1, 0.9, 0.5]
    ordered = [d for _s, d in sorted(zip(scores, docs), key=lambda x: float(x[0]), reverse=True)]
    assert [d.page_content for d in ordered] == ["doc 1", "doc 2", "doc 0"]


def test_select_context_routes_to_late_interaction_when_configured():
    from core.rag_chatbot import DocumentationChatbot
    from core.config import RerankerConfig

    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(
        reranker=RerankerConfig(model="fake-colbert", type="late_interaction"),
        top_n_after_rerank=15, expansion_char_budget=60000,
    )
    bot.vectorstore = None
    bot.bm25_index = None
    bot.reranker = MagicMock()
    bot.reranker.encode_query = lambda queries: "query_emb"
    bot.reranker.encode_document = lambda texts: "doc_embs"
    bot.reranker.similarity = lambda q, d: [[1.0, 2.0]]
    # Cross-encoder path must not fire when late_interaction is configured.
    bot.reranker.predict = MagicMock(side_effect=AssertionError("cross-encoder path used"))

    docs = [Document(page_content="a", metadata={}), Document(page_content="b", metadata={})]
    result = bot._select_context("q", docs)

    assert [d.page_content for d in result] == ["b", "a"]
    bot.reranker.predict.assert_not_called()


def _patch_init_dependencies(monkeypatch, DocumentationChatbot):
    monkeypatch.setattr(DocumentationChatbot, "_load_vectorstore", lambda self: MagicMock())
    monkeypatch.setattr(DocumentationChatbot, "_detect_modules", lambda self: [])
    monkeypatch.setattr(DocumentationChatbot, "_initialize_llm",
                         lambda self, temperature=None, max_tokens=None: MagicMock())
    monkeypatch.setattr(DocumentationChatbot, "_create_prompt", lambda self: MagicMock())
    monkeypatch.setattr(DocumentationChatbot, "_load_bm25_index", lambda self: None)
    monkeypatch.setattr(DocumentationChatbot, "_create_no_rag_prompt", lambda self: MagicMock())


def test_init_skips_loading_reranker_when_skip_reranker_true(monkeypatch):
    """
    no-rag mode never touches self.reranker — loading it (currently a 33M-param
    ColBERT model) is pure per-question subprocess startup cost with zero benefit.
    """
    from core.rag_chatbot import DocumentationChatbot
    _patch_init_dependencies(monkeypatch, DocumentationChatbot)
    reranker_loader = MagicMock()
    monkeypatch.setattr(DocumentationChatbot, "_load_reranker", reranker_loader)

    config = MagicMock(hyde_enabled=False)
    bot = DocumentationChatbot(config, skip_reranker=True)

    reranker_loader.assert_not_called()
    assert bot.reranker is None


def test_init_loads_reranker_by_default(monkeypatch):
    from core.rag_chatbot import DocumentationChatbot
    _patch_init_dependencies(monkeypatch, DocumentationChatbot)
    reranker_sentinel = MagicMock()
    monkeypatch.setattr(DocumentationChatbot, "_load_reranker", MagicMock(return_value=reranker_sentinel))

    config = MagicMock(hyde_enabled=False)
    bot = DocumentationChatbot(config)

    assert bot.reranker is reranker_sentinel


def test_create_no_rag_prompt_excludes_context_and_module_list():
    from core.rag_chatbot import DocumentationChatbot
    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(project_name="ShaperDocs")

    prompt = bot._create_no_rag_prompt()
    rendered = prompt.format(question="What is a Sketch?")

    assert "ShaperDocs" in rendered
    assert "What is a Sketch?" in rendered
    assert "{context}" not in rendered
    assert "Available modules" not in rendered


def test_ask_no_rag_returns_answer_with_empty_sources_and_no_rag_filter():
    from core.rag_chatbot import DocumentationChatbot
    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(project_name="ShaperDocs")
    bot.no_rag_prompt = bot._create_no_rag_prompt()
    bot.llm = RunnableLambda(lambda _: "A sketch is a 2D profile.")

    result = bot.ask_no_rag("What is a Sketch?")

    assert result["answer"] == "A sketch is a 2D profile."
    assert result["sources"] == []
    assert result["filters"] == {"mode": "no-rag"}
    assert result["error"] is None


def test_ask_no_rag_returns_error_on_llm_failure():
    from core.rag_chatbot import DocumentationChatbot
    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(project_name="ShaperDocs")
    bot.no_rag_prompt = bot._create_no_rag_prompt()

    def _raise(_):
        raise RuntimeError("endpoint down")
    bot.llm = RunnableLambda(_raise)

    result = bot.ask_no_rag("What is a Sketch?")

    assert result["answer"] is None
    assert result["sources"] == []
    assert result["filters"] == {"mode": "no-rag"}
    assert result["error"] == "endpoint down"


# --- Embedding model / dimension compatibility with the stored ChromaDB ---

def _compat_bot(model="all-MiniLM-L6-v2"):
    from core.rag_chatbot import DocumentationChatbot
    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock()
    bot.config.embedding.model = model
    return bot


def _fake_store(metadata=None, stored_dim=384):
    store = MagicMock()
    store._collection.metadata = metadata
    embeddings = [[0.0] * stored_dim] if stored_dim else []
    store._collection.get.return_value = {"embeddings": embeddings}
    return store


def _fake_embeddings(dim):
    emb = MagicMock()
    emb.embed_query.return_value = [0.0] * dim
    return emb


def test_embedding_compat_ok_when_model_and_dimension_match():
    bot = _compat_bot()
    store = _fake_store({"embedding_model": "all-MiniLM-L6-v2"}, stored_dim=384)
    bot._check_embedding_compat(store, _fake_embeddings(384))


def test_embedding_compat_rejects_different_recorded_model():
    bot = _compat_bot(model="all-MiniLM-L12-v2")
    store = _fake_store({"embedding_model": "all-MiniLM-L6-v2"}, stored_dim=384)
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        bot._check_embedding_compat(store, _fake_embeddings(384))


@pytest.mark.parametrize("stored, configured", [
    ("sentence-transformers/all-MiniLM-L6-v2", "all-MiniLM-L6-v2"),
    ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"),
])
def test_embedding_compat_accepts_sentence_transformers_prefix(stored, configured):
    """Bare and 'sentence-transformers/'-prefixed names are the same model."""
    bot = _compat_bot(model=configured)
    store = _fake_store({"embedding_model": stored}, stored_dim=384)
    bot._check_embedding_compat(store, _fake_embeddings(384))


def test_embedding_compat_prefix_does_not_hide_a_different_model():
    bot = _compat_bot(model="sentence-transformers/all-MiniLM-L12-v2")
    store = _fake_store({"embedding_model": "all-MiniLM-L6-v2"}, stored_dim=384)
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        bot._check_embedding_compat(store, _fake_embeddings(384))


def test_embedding_compat_rejects_dimension_mismatch_on_legacy_db():
    """DBs built before the model name was recorded are checked by dimension."""
    bot = _compat_bot(model="BAAI/bge-base-en-v1.5")
    store = _fake_store({"hnsw:space": "cosine"}, stored_dim=384)
    with pytest.raises(ValueError, match="384-d.*768-d"):
        bot._check_embedding_compat(store, _fake_embeddings(768))


def test_embedding_compat_skips_dimension_check_on_empty_collection():
    bot = _compat_bot()
    store = _fake_store(None, stored_dim=0)
    emb = _fake_embeddings(768)
    bot._check_embedding_compat(store, emb)
    emb.embed_query.assert_not_called()


def test_embedding_compat_warns_and_starts_when_endpoint_is_down(capsys):
    """An unreachable API embedder must not stop the chatbot from starting."""
    bot = _compat_bot(model="text-embedding-3-small")
    bot.config.embedding.type = "api"
    bot.config.embedding.base_url = "http://embed.local/v1"
    store = _fake_store({"embedding_model": "text-embedding-3-small"}, stored_dim=1536)
    emb = MagicMock()
    emb.embed_query.side_effect = ConnectionError("Connection refused")
    bot._check_embedding_compat(store, emb)
    out = capsys.readouterr().out
    assert "could not embed a test query with 'text-embedding-3-small' at http://embed.local/v1" in out
    assert "ConnectionError: Connection refused" in out
    assert "until the embedding endpoint is reachable" in out


@pytest.mark.parametrize("configured_timeout, expected", [
    (180.0, 180.0),
    (45.0, 45.0),
    (None, None),
])
def test_initialize_llm_passes_request_timeout(monkeypatch, configured_timeout, expected):
    """_initialize_llm forwards llm.request_timeout as ChatOpenAI's timeout."""
    import core.rag_chatbot as rag_mod
    from core.config import ChatbotConfig

    captured = {}

    def fake_chat_openai(**kwargs):
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(rag_mod, "ChatOpenAI", fake_chat_openai)

    bot = rag_mod.DocumentationChatbot.__new__(rag_mod.DocumentationChatbot)
    bot.config = ChatbotConfig(project_name="test", chromadb_path="/tmp/db/chromadb")
    bot.config.llm.request_timeout = configured_timeout

    bot._initialize_llm()

    assert captured["timeout"] == expected


def test_load_bm25_index_reads_from_chromadb_not_jsonl():
    from core.rag_chatbot import DocumentationChatbot
    from core.bm25_index import BM25Index

    rows = [
        {
            "title": "ModelAPI_Feature",
            "content": "The execute method runs the feature.",
            "url": "classModelAPI__Feature.html",
            "module": "SHAPER",
            "doc_category": "dev",
            "chunk_id": 0,
            "metadata": {"section_id": "classModelAPI__Feature.html#root", "chunk_position": "1/1"},
        },
        {
            "title": "Install",
            "content": "How to install.",
            "url": "install.html",
            "module": "SHAPER",
            "doc_category": "user",
            "chunk_id": 1,
            "metadata": {"section_id": "install.html#root", "chunk_position": "1/1"},
        },
    ]
    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(bm25_enabled=True)
    bot.vectorstore = _fake_vectorstore_from_rows(rows)

    idx = bot._load_bm25_index()

    assert isinstance(idx, BM25Index)
    assert len(idx.rows) == 2
    hits = idx.search("execute feature", k=2)
    assert [h.metadata["url"] for h in hits] == ["classModelAPI__Feature.html"]


def test_corpus_rows_cached_across_bm25_and_section_expansion():
    from core.rag_chatbot import DocumentationChatbot

    sid = "classA.html#__summary"
    vs = _fake_vectorstore_from_rows(_corpus_rows(sid, "A", ["alpha beta", "beta gamma"]))
    bot = DocumentationChatbot.__new__(DocumentationChatbot)
    bot.config = MagicMock(bm25_enabled=True)
    bot.vectorstore = vs

    bot.bm25_index = bot._load_bm25_index()
    text = bot._full_section_text(sid)

    assert text == "A\n\nalpha beta gamma"
    assert vs._collection.get.call_count == 1
