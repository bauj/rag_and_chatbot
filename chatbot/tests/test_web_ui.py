"""Tests for WebUI multi-corpus routing and Gradio interface construction."""

from unittest.mock import MagicMock

from core.config import AgenticConfig, ChatbotConfig
from core.corpus_manager import CorpusManager, CorpusSpec
from ui.web import WebUI


def _make_mock_bot(project_name: str, modules: list[str]):
    bot = MagicMock()
    bot.config = ChatbotConfig(
        project_name=project_name,
        chromadb_path=f"/tmp/{project_name}/chromadb",
        agentic=AgenticConfig(),
    )
    bot.available_modules = list(modules)
    bot.reranker = object()
    bot.hyde_llm = None
    bot.bm25_index = object()
    bot.ask.return_value = {"answer": f"RAG answer from {project_name}", "sources": [], "filters": {}}
    return bot


def _make_mock_agentic(project_name: str):
    ag = MagicMock()
    ag._agentic_cfg = AgenticConfig()
    ag.ask.return_value = {"answer": f"Agentic answer from {project_name}", "sources": [], "filters": {}}
    return ag


def test_handle_message_routes_by_selected_corpus_without_mutating_self():
    bot_a = _make_mock_bot("alpha", ["MOD_A"])
    bot_b = _make_mock_bot("beta", ["MOD_B1", "MOD_B2"])
    ag_a = _make_mock_agentic("alpha")
    ag_b = _make_mock_agentic("beta")

    bots = {"alpha": (bot_a, ag_a), "beta": (bot_b, ag_b)}
    mgr = MagicMock()
    mgr.corpus_names = ["alpha", "beta"]
    mgr.default_corpus = "alpha"
    mgr.get.side_effect = lambda name: bots[name]

    ui = WebUI(bot_a, agentic_chatbot=ag_a, corpus_manager=mgr)

    # Query beta in RAG mode
    out_rag = ui._handle_message(
        "q1", [], "RAG", "All", "All", "Precise (Recommended)", False, 40,
        True, 15, False, True, 2000, 8000, 20, selected_corpus="beta",
    )
    assert "RAG answer from beta" in out_rag
    bot_b.ask.assert_called_once()
    bot_a.ask.assert_not_called()

    # Query beta in Agentic mode
    out_ag = ui._handle_message(
        "q2", [], "Agentic", "All", "All", "Precise (Recommended)", False, 40,
        True, 15, False, True, 2000, 8000, 20, selected_corpus="beta",
    )
    assert "Agentic answer from beta" in out_ag
    ag_b.ask.assert_called_once()
    ag_a.ask.assert_not_called()

    # self.chatbot remained alpha (safe for concurrent users)
    assert ui.chatbot is bot_a
    assert ui.agentic_chatbot is ag_a


def test_handle_message_backwards_compatible_without_selected_corpus():
    bot_a = _make_mock_bot("alpha", ["MOD_A"])
    ui = WebUI(bot_a)

    out = ui._handle_message(
        "q1", [], "RAG", "All", "All", "Precise (Recommended)", False, 40,
        True, 15, False, True, 2000, 8000, 20,
    )
    assert "RAG answer from alpha" in out
    bot_a.ask.assert_called_once()


def test_build_gradio_interface_single_and_multi_corpus():
    bot_a = _make_mock_bot("alpha", ["MOD_A"])
    bot_b = _make_mock_bot("beta", ["MOD_B"])
    ag_a = _make_mock_agentic("alpha")
    ag_b = _make_mock_agentic("beta")

    # Single-corpus build (no corpus_manager)
    ui_single = WebUI(bot_a, agentic_chatbot=ag_a)
    demo_single = ui_single._build_gradio_interface()
    assert demo_single is not None

    # Multi-corpus build (real CorpusManager with mocked classes)
    specs = [
        CorpusSpec("alpha", "/tmp/alpha/chromadb", bot_a.config),
        CorpusSpec("beta", "/tmp/beta/chromadb", bot_b.config),
    ]
    created_bots = {"alpha": bot_a, "beta": bot_b}
    created_ag = {"alpha": ag_a, "beta": ag_b}
    mgr = CorpusManager(
        specs,
        chatbot_cls=lambda cfg, **kw: created_bots[cfg.project_name],
        agentic_cls=lambda cfg, **kw: created_ag[cfg.project_name],
        preload_first=True,
    )
    ui_multi = WebUI(bot_a, agentic_chatbot=ag_a, corpus_manager=mgr)
    demo_multi = ui_multi._build_gradio_interface()
    assert demo_multi is not None
    assert mgr.is_loaded("alpha")
    assert not mgr.is_loaded("beta")  # still lazy!


def test_source_links_http_local_mounted_and_excerpt_fallback(tmp_path):
    docs_root = tmp_path / "doc_ThermoCalc"
    (docs_root / "content" / "guide").mkdir(parents=True)
    (docs_root / "content" / "guide" / "eq.htm").write_text("<html><body>Equilibrium</body></html>")

    bot = _make_mock_bot("thermocalc", ["TC"])

    # 1) Without docs_dirs: http(s) stays clickable, relative path falls back to bold + collapsible excerpt
    ui_no_docs = WebUI(bot)
    md_fallback = ui_no_docs._format_answer_markdown({
        "answer": "Here is how.",
        "sources": [
            {"title": "Online Doc", "url": "https://example.com/page.html", "module": "TC", "doc_category": "user"},
            {
                "title": "Equilibrium Calc",
                "url": "guide/eq.htm",
                "module": "TC",
                "doc_category": "user",
                "content": "Select components and conditions to calculate equilibrium.",
            },
        ],
        "filters": {},
    })
    assert "[Online Doc](https://example.com/page.html)" in md_fallback
    assert "**2. [TC/user] Equilibrium Calc** (`guide/eq.htm`)" in md_fallback
    assert "[Equilibrium Calc](guide/eq.htm)" not in md_fallback
    assert "<details>\n<summary>View excerpt</summary>" in md_fallback
    assert "> Select components and conditions" in md_fallback

    # Verify BS4 one-token-per-line reflow + punctuation cleanup
    reflowed = WebUI._clean_excerpt("The\nThermo-Calc\nDocumentation\n: Included\n( here ) .\n\nNext para.")
    assert reflowed == "The Thermo-Calc Documentation: Included (here).\n\nNext para."

    # 2) With docs_dirs pointing to doc_ThermoCalc (parent of content/): resolves to /local-docs/...
    ui_with_docs = WebUI(bot, docs_dirs={"thermocalc": str(docs_root)})
    md_mounted = ui_with_docs._format_answer_markdown(
        {
            "answer": "Here is how.",
            "sources": [
                {"title": "Equilibrium Calc", "url": "guide/eq.htm#sec1", "module": "TC", "doc_category": "user"},
            ],
            "filters": {},
        },
        corpus_name="thermocalc",
    )
    assert "[Equilibrium Calc](/local-docs/thermocalc/content/guide/eq.htm#sec1)" in md_mounted
    assert "<details>" not in md_mounted


def test_web_ui_save_defaults_button_and_callback():
    bot = _make_mock_bot("alpha", ["MOD_A"])
    bot.config.temperature = 0.2
    ag = _make_mock_agentic("alpha")
    captured = {}

    def on_save(payload: dict) -> str:
        captured.update(payload)
        return "Saved defaults."

    ui = WebUI(bot, agentic_chatbot=ag, on_save_defaults=on_save)
    # Build real Gradio Blocks interface to verify wiring without errors
    demo = ui._build_gradio_interface()
    assert demo is not None

    status = ui._handle_save_defaults(
        search_depth=50,
        deep_dive=False,
        bm25_enabled=True,
        reranker_enabled=False,
        top_n=10,
        hyde_enabled=False,  # bot.hyde_llm is None -> sent as None
        response_style="Balanced",
        answer_length=3000,
        max_chars_per_page=10000,
        max_steps=12,
    )
    assert status == "Saved defaults."
    assert captured == {
        "search_depth": 50,
        "deep_dive": False,
        "top_n": 10,
        "bm25_enabled": True,
        "reranker_enabled": False,
        "hyde_enabled": None,
        "temperature": 0.2,
        "max_tokens": 3000,
        "max_chars_per_page": 10000,
        "max_steps": 12,
    }
