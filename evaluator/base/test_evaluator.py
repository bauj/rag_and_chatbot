"""Tests for evaluator.py's judge-response parsing."""
import json
from unittest.mock import MagicMock

import pytest

from evaluator.base.evaluator import MistralLLM


class _FakeGrade(dict):
    """Minimal stand-in for the {score, explanation} TypedDict schema."""


def _bot_with_response(content: str) -> MistralLLM:
    bot = MistralLLM(api_url="http://fake", model="m", api_key="k")
    bot.with_structured_output(_FakeGrade)
    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.raise_for_status = lambda: None
    fake_response.json.return_value = {
        "choices": [{"message": {"content": content}}]
    }
    bot._post = MagicMock(return_value=fake_response)
    return bot


def test_invoke_parses_clean_json():
    bot = _bot_with_response('{"score": 8, "explanation": "fine"}')
    result = bot.invoke([{"role": "user", "content": "grade this"}])
    assert result == {"score": 8, "explanation": "fine"}


def test_invoke_parses_json_wrapped_in_markdown_fence():
    """
    Some judge endpoints accept response_format=json_schema with HTTP 200
    but still reply in a ```json ... ``` fence instead of raw JSON. Before
    the fix, this fell all the way through to {"content": <fenced text>},
    which has no "score" key and gets misread as a grading failure.
    """
    fenced = '```json\n{\n  "score": 8,\n  "explanation": "The document is relevant."\n}\n```'
    bot = _bot_with_response(fenced)
    result = bot.invoke([{"role": "user", "content": "grade this"}])
    assert result == {"score": 8, "explanation": "The document is relevant."}


def test_invoke_parses_json_wrapped_in_plain_fence():
    fenced = '```\n{"score": 5, "explanation": "ok"}\n```'
    bot = _bot_with_response(fenced)
    result = bot.invoke([{"role": "user", "content": "grade this"}])
    assert result == {"score": 5, "explanation": "ok"}


def test_invoke_falls_back_to_content_dict_when_truly_unparseable():
    bot = _bot_with_response("not json at all, no fence either")
    result = bot.invoke([{"role": "user", "content": "grade this"}])
    assert result == {"content": "not json at all, no fence either"}


def test_invoke_salvages_json_with_missing_explanation_quote():
    """
    The judge LLM occasionally drops the opening quote on "explanation"
    (task #144): {"explanation":The text says X} instead of
    {"explanation":"The text says X"}. Otherwise valid JSON.
    """
    malformed = '{"score": 8, "explanation":The text supports the answer."}'
    bot = _bot_with_response(malformed)
    result = bot.invoke([{"role": "user", "content": "grade this"}])
    assert result == {"score": 8, "explanation": "The text supports the answer."}


def test_run_evaluation_only_runs_requested_metrics(monkeypatch):
    """
    no-rag mode has no retrieved documents, so groundedness/retrieval_relevance
    are meaningless — run_evaluation's `metrics` param lets a caller skip them
    entirely rather than running (and paying for) a judge call that grades
    "no documents" every time.
    """
    import evaluator.base.evaluator as ev

    monkeypatch.setattr(ev, "correctness", MagicMock(return_value={"score": 9, "explanation": "ok"}))
    monkeypatch.setattr(ev, "relevance", MagicMock(return_value={"score": 8, "explanation": "ok"}))
    groundedness_mock = MagicMock(return_value={"score": 0, "explanation": "should not be called"})
    retrieval_relevance_mock = MagicMock(return_value={"score": 0, "explanation": "should not be called"})
    monkeypatch.setattr(ev, "groundedness", groundedness_mock)
    monkeypatch.setattr(ev, "retrieval_relevance", retrieval_relevance_mock)

    result = ev.run_evaluation(
        "q", {"answer": "a", "documents": []}, "ref",
        metrics=["correctness", "relevance"],
    )

    assert set(result.keys()) == {"correctness", "relevance"}
    groundedness_mock.assert_not_called()
    retrieval_relevance_mock.assert_not_called()


def test_ask_chatbot_inprocess_propagates_error_on_normal_return(monkeypatch):
    """A chatbot that returns {answer: None, error: <msg>} without raising must
    have its error string surfaced, not silently dropped."""
    import evaluator.base.evaluator as ev

    fake_bot = MagicMock()
    fake_bot.ask.return_value = {"answer": None, "error": "transient API error", "sources": []}
    monkeypatch.setattr(ev, "_inprocess_chatbot", fake_bot)
    monkeypatch.setattr(ev, "EVAL_MODE", "rag")

    out = ev._ask_chatbot_inprocess("q", timeout_seconds=None)

    assert out["error"] == "transient API error"
    assert out["answer"] is None


def test_init_inprocess_agentic_wires_reranker_and_section_expand(monkeypatch):
    """Agentic eval must load the reranker and inject both the reranker score fn
    and the section-expand fn, or section-level retrieval measures nothing."""
    import os
    import sys
    import evaluator.base.evaluator as ev

    chatbot_dir = os.path.abspath(os.path.join(os.path.dirname(ev.__file__), "..", "..", "chatbot"))
    sys.path.insert(0, chatbot_dir)
    monkeypatch.setattr(ev, "CHATBOT_DIR", chatbot_dir)
    import core

    captured = {}

    class FakeDoc:
        def __init__(self, config, skip_reranker=False):
            captured["skip_reranker"] = skip_reranker
            captured["doc"] = self
            self.vectorstore = "VS"
            self.bm25_index = "BM"
            self.reranker = object()
            self.corpus_rows = ["ROW"]

        def score_against_query(self, *a):
            return []

        def expand_sections(self, *a, **k):
            return []

    class FakeAgentic:
        def __init__(self, config, **kwargs):
            captured["agentic_kwargs"] = kwargs

    monkeypatch.setattr(core, "DocumentationChatbot", FakeDoc)
    monkeypatch.setattr(core, "AgenticChatbot", FakeAgentic)
    monkeypatch.setattr(core.ChatbotConfig, "load", staticmethod(lambda p: object()))
    monkeypatch.setattr(ev, "EVAL_MODE", "agentic")

    ev._init_inprocess_chatbot()

    assert captured["skip_reranker"] is False
    kw = captured["agentic_kwargs"]
    assert kw["reranker_score_fn"] == captured["doc"].score_against_query
    assert kw["section_select_fn"] == captured["doc"].expand_sections
    assert kw["corpus_rows"] == ["ROW"]


def test_run_evaluation_defaults_to_all_metrics(monkeypatch):
    import evaluator.base.evaluator as ev

    for name in ("correctness", "relevance", "groundedness", "retrieval_relevance"):
        monkeypatch.setattr(ev, name, MagicMock(return_value={"score": 5, "explanation": "ok"}))

    result = ev.run_evaluation("q", {"answer": "a", "documents": []}, "ref")

    assert set(result.keys()) == {"correctness", "relevance", "groundedness", "retrieval_relevance"}


def test_build_arg_parser_accepts_override_flags():
    import evaluator.base.evaluator as ev

    args = ev.build_arg_parser().parse_args([
        "--config", "/tmp/eval_cfg.json",
        "--chatbot-config", "/tmp/bot_cfg.json",
        "--dataset", "/tmp/ds.json",
        "--output", "/tmp/out.json",
        "--limit", "3",
        "--workers", "2",
        "--timeout", "120",
    ])
    assert args.config == "/tmp/eval_cfg.json"
    assert args.chatbot_config == "/tmp/bot_cfg.json"
    assert args.dataset == "/tmp/ds.json"
    assert args.output == "/tmp/out.json"
    assert args.limit == 3
    assert args.workers == 2
    assert args.timeout == 120


def test_apply_evaluator_config_and_custom_paths(tmp_path, monkeypatch):
    import evaluator.base.evaluator as ev

    # Preserve module globals so other tests aren't affected
    saved = {
        k: getattr(ev, k)
        for k in (
            "evaluator_config", "llm_config", "LLM_API_URL", "LLM_MODEL",
            "LLM_API_KEY", "SSL_CERTIF", "CHATBOT_DIR", "EXTRACTION_DIR",
            "evaluator_options", "AGENTIC_MODE", "EVAL_MODE",
            "EVAL_METRICS_FOR_MODE", "grader_llm",
        )
    }
    try:
        for env_var in ("MISTRAL_API_URL", "MISTRAL_MODEL", "MISTRAL_API_KEY", "SSL_CERTIF", "CHATBOT_DIR"):
            monkeypatch.delenv(env_var, raising=False)

        cfg_path = tmp_path / "custom_eval.json"
        cfg_path.write_text(json.dumps({
            "chatbot_path": "/tmp/custom_chatbot",
            "llm": {
                "base_url": "http://judge.local/v1",
                "model": "judge-model",
                "api_key": "judge-key",
                "ssl_cert_file": "/tmp/custom.crt",
            },
            "evaluator_options": {"mode": "agentic"},
        }))

        ev._apply_evaluator_config(cfg_path)
        assert ev.LLM_API_URL == "http://judge.local/v1"
        assert ev.LLM_MODEL == "judge-model"
        assert ev.LLM_API_KEY == "judge-key"
        assert ev.SSL_CERTIF == "/tmp/custom.crt"
        assert ev.CHATBOT_DIR == "/tmp/custom_chatbot"
        assert ev.EVAL_MODE == "agentic"
        assert ev.grader_llm.api_url == "http://judge.local/v1"
        assert ev.grader_llm.model == "judge-model"

        ds_path = tmp_path / "custom_ds.json"
        ds_path.write_text(json.dumps([{"inputs": {"question": "Q?"}, "outputs": {"answer": "A."}}]))
        loaded = ev._load_examples(ds_path)
        assert loaded == [{"inputs": {"question": "Q?"}, "outputs": {"answer": "A."}}]
    finally:
        for k, v in saved.items():
            setattr(ev, k, v)
