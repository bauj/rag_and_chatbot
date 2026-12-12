"""Tests for chatbot configuration management."""

import json
import pytest
from core.config import ChatbotConfig


def test_agentic_config_defaults():
    from core.config import AgenticConfig
    cfg = AgenticConfig()
    assert cfg.max_chars_per_page == 8000


def test_agentic_config_custom_values():
    from core.config import AgenticConfig
    cfg = AgenticConfig(max_chars_per_page=4000)
    assert cfg.max_chars_per_page == 4000


def test_agentic_config_section_defaults():
    from core.config import AgenticConfig
    cfg = AgenticConfig()
    assert cfg.section_top_n == 5
    assert cfg.section_char_budget == 15000


def test_agentic_config_section_custom_from_json(tmp_path):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "agentic": {
            "section_top_n": 8,
            "section_char_budget": 25000,
        }
    }))
    cfg = ChatbotConfig.load(str(config_json))
    assert cfg.agentic.section_top_n == 8
    assert cfg.agentic.section_char_budget == 25000


def test_chatbot_config_agentic_from_json(tmp_path):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "project_name": "test",
        "chromadb_path": "/tmp/db",
        "agentic": {
            "max_chars_per_page": 4000,
        }
    }))
    cfg = ChatbotConfig.load(str(config_json))
    assert cfg.agentic is not None
    assert cfg.agentic.max_chars_per_page == 4000


def test_chatbot_config_agentic_empty_dict_enables_agentic_mode(tmp_path):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "project_name": "test",
        "chromadb_path": "/tmp/db",
        "agentic": {},
    }))
    cfg = ChatbotConfig.load(str(config_json))
    assert cfg.agentic is not None
    assert cfg.agentic.max_steps == 20


def test_chatbot_config_legacy_page_index_path_warns_and_ignores(tmp_path, capsys):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "project_name": "test",
        "chromadb_path": "/tmp/db",
        "agentic": {
            "page_index_path": "/tmp/old_page_index.json",
            "max_steps": 12,
        },
    }))
    cfg = ChatbotConfig.load(str(config_json))
    out = capsys.readouterr().out
    assert cfg.agentic is not None
    assert cfg.agentic.max_steps == 12
    assert "page_index_path" in out and "deprecated" in out.lower()


def test_chatbot_config_agentic_null_from_json(tmp_path):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "project_name": "test",
        "chromadb_path": "/tmp/db",
        "agentic": None,
    }))
    cfg = ChatbotConfig.load(str(config_json))
    assert cfg.agentic is None


def test_bm25_enabled_defaults_true():
    cfg = ChatbotConfig(project_name="test", chromadb_path="/tmp/db/chromadb")
    assert cfg.bm25_enabled is True


def test_bm25_enabled_from_json(tmp_path):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "project_name": "test",
        "chromadb_path": "/tmp/db/chromadb",
        "bm25_enabled": True,
    }))
    cfg = ChatbotConfig.load(str(config_json))
    assert cfg.bm25_enabled is True


def test_agentic_config_max_steps_default():
    from core.config import AgenticConfig
    cfg = AgenticConfig()
    assert cfg.max_steps == 20


def test_agentic_config_max_steps_custom():
    from core.config import AgenticConfig
    cfg = AgenticConfig(max_steps=10)
    assert cfg.max_steps == 10


def test_k_retrieve_defaults_none():
    """None = backwards compatible: per-channel retrieval depth equals the pool size."""
    cfg = ChatbotConfig(project_name="test", chromadb_path="/tmp/db/chromadb")
    assert cfg.k_retrieve is None


def test_k_retrieve_from_json(tmp_path):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "project_name": "test",
        "chromadb_path": "/tmp/db/chromadb",
        "k_retrieve": 80,
    }))
    cfg = ChatbotConfig.load(str(config_json))
    assert cfg.k_retrieve == 80


def test_title_boost_enabled_defaults_true():
    cfg = ChatbotConfig(project_name="test", chromadb_path="/tmp/db/chromadb")
    assert cfg.title_boost_enabled is True


def test_title_boost_enabled_from_json(tmp_path):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "project_name": "test",
        "chromadb_path": "/tmp/db/chromadb",
        "title_boost_enabled": True,
    }))
    cfg = ChatbotConfig.load(str(config_json))
    assert cfg.title_boost_enabled is True


def test_llm_config_request_timeout_default():
    from core.config import LLMConfig
    cfg = LLMConfig()
    assert cfg.request_timeout == 180.0


def test_llm_config_request_timeout_from_json(tmp_path):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "project_name": "test",
        "chromadb_path": "/tmp/db/chromadb",
        "llm": {"request_timeout": 90},
    }))
    cfg = ChatbotConfig.load(str(config_json))
    assert cfg.llm.request_timeout == 90


def test_llm_config_request_timeout_null_from_json(tmp_path):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({
        "project_name": "test",
        "chromadb_path": "/tmp/db/chromadb",
        "llm": {"request_timeout": None},
    }))
    cfg = ChatbotConfig.load(str(config_json))
    assert cfg.llm.request_timeout is None


@pytest.mark.parametrize("bad_timeout", [0, -1, -0.5])
def test_llm_config_request_timeout_non_positive_raises(bad_timeout):
    from core.config import LLMConfig
    with pytest.raises(ValueError, match="request_timeout"):
        LLMConfig(request_timeout=bad_timeout)
