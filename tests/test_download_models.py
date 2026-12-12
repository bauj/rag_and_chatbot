"""Unit tests for download_models.py selective download CLI."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import download_models


def _patch_snapshot(monkeypatch):
    calls = []

    def _fake_snapshot(*, repo_id, ignore_patterns=None):
        calls.append((repo_id, ignore_patterns))
        return f"/fake/cache/{repo_id}"

    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_snapshot)
    return calls


def test_list_profiles_prints_all_profiles_without_downloading(monkeypatch, capsys):
    calls = _patch_snapshot(monkeypatch)
    rc = download_models.main(["--list-profiles"])
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == []
    for name in ("recommended", "english-fast", "multilingual", "cross-encoder"):
        assert name in out


def test_default_downloads_recommended_profile_via_snapshot(monkeypatch):
    calls = _patch_snapshot(monkeypatch)
    rc = download_models.main([])

    assert rc == 0
    assert [repo for repo, _ in calls] == [
        "ibm-granite/granite-embedding-97m-multilingual-r2",
        "answerdotai/answerai-colbert-small-v1",
    ]
    assert all(patterns == download_models._IGNORE_PATTERNS for _, patterns in calls)


def test_profile_cross_encoder(monkeypatch):
    calls = _patch_snapshot(monkeypatch)
    rc = download_models.main(["--profile", "cross-encoder"])

    assert rc == 0
    assert [repo for repo, _ in calls] == [
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-reranker-v2-m3",
    ]


def test_profile_multilingual(monkeypatch):
    calls = _patch_snapshot(monkeypatch)
    rc = download_models.main(["--profile", "multilingual"])

    assert rc == 0
    assert [repo for repo, _ in calls] == [
        "ibm-granite/granite-embedding-97m-multilingual-r2",
        "VAGOsolutions/SauerkrautLM-Multi-ModernColBERT",
    ]


def test_explicit_embedding_normalizes_shorthand(monkeypatch):
    calls = _patch_snapshot(monkeypatch)
    rc = download_models.main(["--embedding", "all-MiniLM-L6-v2"])

    assert rc == 0
    assert [repo for repo, _ in calls] == ["sentence-transformers/all-MiniLM-L6-v2"]


def test_explicit_reranker_only(monkeypatch):
    calls = _patch_snapshot(monkeypatch)
    rc = download_models.main(["--reranker", "BAAI/bge-reranker-v2-m3"])

    assert rc == 0
    assert [repo for repo, _ in calls] == ["BAAI/bge-reranker-v2-m3"]


def test_dry_run_prints_plan_without_downloading(monkeypatch, capsys):
    calls = _patch_snapshot(monkeypatch)
    rc = download_models.main(["--profile", "english-fast", "--dry-run"])
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == []
    assert "all-MiniLM-L6-v2" in out
    assert "answerai-colbert-small-v1" in out


def test_from_config_reads_local_models_and_deduplicates(tmp_path, monkeypatch):
    calls = _patch_snapshot(monkeypatch)
    ext_cfg = tmp_path / "extraction.json"
    bot_cfg = tmp_path / "chatbot.json"
    ext_cfg.write_text(json.dumps({
        "embedding": {"model": "all-MiniLM-L6-v2", "type": "local"},
    }))
    bot_cfg.write_text(json.dumps({
        "embedding": {"model": "sentence-transformers/all-MiniLM-L6-v2", "type": "local"},
        "reranker": {"model": "answerdotai/answerai-colbert-small-v1", "type": "late_interaction"},
    }))

    rc = download_models.main(["--from-config", str(ext_cfg), str(bot_cfg)])

    assert rc == 0
    assert [repo for repo, _ in calls] == [
        "sentence-transformers/all-MiniLM-L6-v2",
        "answerdotai/answerai-colbert-small-v1",
    ]


def test_from_config_skips_api_embedder_and_null_reranker(tmp_path, monkeypatch, capsys):
    calls = _patch_snapshot(monkeypatch)
    bot_cfg = tmp_path / "chatbot.json"
    bot_cfg.write_text(json.dumps({
        "embedding": {"model": "text-embedding-3-small", "type": "api"},
        "reranker": None,
    }))

    rc = download_models.main(["--from-config", str(bot_cfg)])
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == []
    assert "No local models" in out


def test_from_config_missing_file_returns_nonzero(tmp_path, monkeypatch):
    _patch_snapshot(monkeypatch)
    rc = download_models.main(["--from-config", str(tmp_path / "missing.json")])
    assert rc != 0
