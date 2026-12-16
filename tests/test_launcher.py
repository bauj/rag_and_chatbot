"""Unit tests for the launcher package (profile, corpus, models, runner, cli)."""

import json
import os
from pathlib import Path
import stat
from unittest.mock import MagicMock

import chromadb
import pytest

from launcher.cli import flow_settings, main as cli_main
from launcher.corpus import (
    CorpusInfo,
    derive_display_name,
    discover_and_inspect,
    discover_chromadbs,
    inspect_chromadb,
)
from launcher.models import (
    build_hf_download_env,
    ensure_models_available,
    is_model_cached,
    resolve_hf_home,
)
from launcher.profile import (
    AgenticSettings,
    LLMSettings,
    LauncherProfile,
    RagSettings,
    default_profile_path,
    effective_llm,
    load_profile,
    mask_secret,
    save_profile,
)
from launcher.runner import (
    build_chatbot_config_dict,
    build_extraction_config_dict,
    count_html_files,
    make_save_defaults_callback,
    normalize_dataset_file,
    sanitize_project_name,
)


# ---------------------------------------------------------------------------
# profile.py
# ---------------------------------------------------------------------------


def test_profile_save_load_roundtrip_and_permissions(tmp_path):
    p = tmp_path / "subdir" / "profile.json"
    prof = LauncherProfile(
        llm=LLMSettings(
            base_url="https://llm.internal/v1",
            api_key="sk-secret-9876",
            model="gemma4:31b",
            ssl_cert_file="/etc/ssl/corp.pem",
        ),
        hf_cache_dir="/opt/hf",
        default_dbs_dir="/opt/dbs",
    )
    save_profile(prof, p)
    assert p.exists()
    mode = stat.S_IMODE(os.stat(p).st_mode)
    assert mode == 0o600

    loaded = load_profile(p)
    assert loaded.llm.base_url == "https://llm.internal/v1"
    assert loaded.llm.api_key == "sk-secret-9876"
    assert loaded.llm.ssl_cert_file == "/etc/ssl/corp.pem"
    assert loaded.hf_cache_dir == "/opt/hf"
    assert loaded.default_dbs_dir == "/opt/dbs"


def test_effective_llm_env_overrides_without_mutating_profile(monkeypatch):
    prof = LauncherProfile(
        llm=LLMSettings(base_url="http://saved/v1", api_key="saved-key", model="saved-model")
    )
    monkeypatch.setenv("LLM_BASE_URL", "http://env/v1")
    monkeypatch.setenv("LLM_API_KEY", "env-key")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    monkeypatch.setenv("LLM_SSL_CERT_FILE", "/tmp/env.crt")

    eff = effective_llm(prof)
    assert eff.base_url == "http://env/v1"
    assert eff.api_key == "env-key"
    assert eff.model == "env-model"
    assert eff.ssl_cert_file == "/tmp/env.crt"
    # Original profile untouched
    assert prof.llm.base_url == "http://saved/v1"
    assert prof.llm.api_key == "saved-key"


def test_default_profile_path_respects_env(monkeypatch, tmp_path):
    custom = tmp_path / "custom.json"
    monkeypatch.setenv("RAG_LAUNCHER_PROFILE", str(custom))
    assert default_profile_path() == custom


def test_mask_secret():
    assert mask_secret("") == "(not set)"
    assert mask_secret(None) == "(not set)"
    assert mask_secret("abc") == "***"
    assert mask_secret("sk-12345678") == "***...5678"


# ---------------------------------------------------------------------------
# corpus.py
# ---------------------------------------------------------------------------


def _create_temp_chromadb(db_dir: Path, collection_name: str, embedding_model: str | None, n_docs: int):
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    meta = {"embedding_model": embedding_model} if embedding_model else None
    col = client.get_or_create_collection(name=collection_name, metadata=meta)
    if n_docs:
        col.add(
            ids=[f"id_{i}" for i in range(n_docs)],
            documents=[f"doc text {i}" for i in range(n_docs)],
            embeddings=[[0.1, 0.2, 0.3] for _ in range(n_docs)],
        )


def test_discover_and_inspect_chromadbs_depth_and_disambiguation(tmp_path):
    db1 = tmp_path / "dbs" / "thermocalc" / "chromadb"
    db2 = tmp_path / "dbs" / "materials_studio"
    _create_temp_chromadb(db1, "thermocalc_documentation", "ibm-granite/granite-embedding-97m-multilingual-r2", 3)
    _create_temp_chromadb(db2, "ms_documentation", None, 2)

    found = discover_chromadbs(str(tmp_path / "dbs"))
    assert set(found) == {db1.resolve(), db2.resolve()}

    infos = discover_and_inspect(str(tmp_path / "dbs"))
    by_name = {i.name: i for i in infos}
    assert set(by_name.keys()) == {"thermocalc", "materials_studio"}
    assert by_name["thermocalc"].collection_name == "thermocalc_documentation"
    assert by_name["thermocalc"].embedding_model == "ibm-granite/granite-embedding-97m-multilingual-r2"
    assert by_name["thermocalc"].chunk_count == 3
    assert by_name["materials_studio"].embedding_model is None
    assert by_name["materials_studio"].chunk_count == 2

    # Duplicate display names get disambiguated
    dup1 = tmp_path / "a" / "shared" / "chromadb"
    dup2 = tmp_path / "b" / "shared" / "chromadb"
    _create_temp_chromadb(dup1, "col1", "all-MiniLM-L6-v2", 1)
    _create_temp_chromadb(dup2, "col2", "all-MiniLM-L6-v2", 1)
    dup_infos = discover_and_inspect(f"{dup1}, {dup2}")
    assert [i.name for i in dup_infos] == ["shared", "shared_2"]


def test_derive_display_name(tmp_path):
    p1 = tmp_path / "thermocalc_granite_docs_extracted" / "chromadb"
    p1.mkdir(parents=True)
    assert derive_display_name(p1) == "thermocalc_granite_docs_extracted"
    p2 = tmp_path / "my_corpus_db"
    p2.mkdir(parents=True)
    assert derive_display_name(p2) == "my_corpus_db"


# ---------------------------------------------------------------------------
# models.py
# ---------------------------------------------------------------------------


def test_resolve_hf_home_precedence(monkeypatch, tmp_path):
    prof = LauncherProfile(hf_cache_dir=str(tmp_path / "from_profile"))
    monkeypatch.delenv("HF_HOME", raising=False)
    assert resolve_hf_home(prof) == (tmp_path / "from_profile").resolve()

    monkeypatch.setenv("HF_HOME", str(tmp_path / "from_env"))
    assert resolve_hf_home(prof) == (tmp_path / "from_env").resolve()

    assert resolve_hf_home(prof, session_hf_home=str(tmp_path / "from_session")) == (
        tmp_path / "from_session"
    ).resolve()


def test_build_hf_download_env_never_passes_llm_ssl_cert_or_offline(tmp_path):
    cert = str(tmp_path / "internal_llm.crt")
    base_env = {
        "PATH": "/usr/bin",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_CACHE": str(tmp_path / "stale_other" / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(tmp_path / "stale_other" / "hub"),
        "SSL_CERT_FILE": cert,
        "REQUESTS_CA_BUNDLE": cert,
    }
    env = build_hf_download_env(tmp_path / "hf", llm_ssl_cert_file=cert, base_env=base_env)
    expected_hf = (tmp_path / "hf").resolve()
    assert env["HF_HOME"] == str(expected_hf)
    assert env["HF_HUB_CACHE"] == str(expected_hf / "hub")
    assert env["HUGGINGFACE_HUB_CACHE"] == str(expected_hf / "hub")
    assert "HF_HUB_OFFLINE" not in env
    assert "TRANSFORMERS_OFFLINE" not in env
    assert "HF_DATASETS_OFFLINE" not in env
    assert "SSL_CERT_FILE" not in env
    assert "REQUESTS_CA_BUNDLE" not in env


def test_is_model_cached_respects_download_ignore_patterns(tmp_path):
    """Regression: download_models.py skips ONNX/OpenVINO/TF/Flax/Rust files via
    _IGNORE_PATTERNS. huggingface_hub >= 1.24 caches the full repo tree and raises
    IncompleteSnapshotError unless is_model_cached passes the same ignore_patterns."""
    from huggingface_hub._snapshot_download import TreeCacheEntry, write_tree_cache

    hf_home = tmp_path / "hf"
    repo_dir = hf_home / "hub" / "models--org--demo"
    commit = "a" * 40
    snap = repo_dir / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors").write_text("weights")
    refs = repo_dir / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text(commit)

    write_tree_cache(
        str(repo_dir),
        commit,
        {
            "config.json": TreeCacheEntry(size=2, blob_id="b1"),
            "model.safetensors": TreeCacheEntry(size=7, blob_id="b2"),
            "onnx/model.onnx": TreeCacheEntry(size=100, blob_id="b3"),
            "openvino/openvino_model.xml": TreeCacheEntry(size=100, blob_id="b4"),
            "tf_model.h5": TreeCacheEntry(size=100, blob_id="b5"),
            "flax_model.msgpack": TreeCacheEntry(size=100, blob_id="b6"),
            "rust_model.ot": TreeCacheEntry(size=100, blob_id="b7"),
        },
    )

    assert is_model_cached("org/demo", hf_home) is True

    # Removing an actually required PyTorch file must still report missing.
    (snap / "model.safetensors").unlink()
    assert is_model_cached("org/demo", hf_home) is False


def test_resolve_hf_home_normalizes_hub_subdir(tmp_path, monkeypatch):
    hf_home = tmp_path / "my_hf"
    (hf_home / "hub" / "models--org--demo").mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(hf_home / "hub"))
    assert resolve_hf_home(LauncherProfile()) == hf_home.resolve()


def test_ensure_models_available_switch_hf_home_and_cancel(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    cache_empty = tmp_path / "empty_cache"
    cache_full = tmp_path / "full_cache"
    cache_empty.mkdir()
    cache_full.mkdir()

    prof = LauncherProfile(hf_cache_dir=str(cache_empty))
    saved = []

    def fake_find_missing(req, hf_home):
        if Path(hf_home).resolve() == cache_full.resolve():
            return []
        return [("embedding", "ibm-granite/granite-embedding-97m-multilingual-r2")]

    answers = iter(["2", str(cache_full)])
    resolved = ensure_models_available(
        [("embedding", "ibm-granite/granite-embedding-97m-multilingual-r2")],
        prof,
        input_fn=lambda _: next(answers),
        print_fn=lambda _: None,
        save_fn=lambda p: (saved.append(p.hf_cache_dir) or tmp_path / "p.json"),
        find_missing_fn=fake_find_missing,
    )
    assert resolved == cache_full.resolve()
    assert prof.hf_cache_dir == str(cache_full.resolve())
    assert len(saved) == 1

    # Cancel returns None
    prof2 = LauncherProfile(hf_cache_dir=str(cache_empty))
    monkeypatch.delenv("HF_HOME", raising=False)
    cancelled = ensure_models_available(
        [("embedding", "ibm-granite/granite-embedding-97m-multilingual-r2")],
        prof2,
        input_fn=lambda _: "3",
        print_fn=lambda _: None,
        find_missing_fn=fake_find_missing,
    )
    assert cancelled is None


# ---------------------------------------------------------------------------
# runner.py
# ---------------------------------------------------------------------------


def test_normalize_dataset_file_nested_and_flat(tmp_path):
    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps([{"inputs": {"question": "Q1"}, "outputs": {"answer": "A1"}}]))
    assert normalize_dataset_file(nested, tmp_path) == nested.resolve()

    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps([{"question": "Q1", "answer": "A1"}]))
    out = normalize_dataset_file(flat, tmp_path)
    assert out != flat
    assert json.loads(out.read_text()) == [{"inputs": {"question": "Q1"}, "outputs": {"answer": "A1"}}]

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"foo": "bar"}]))
    with pytest.raises(ValueError, match="Unsupported dataset schema"):
        normalize_dataset_file(bad, tmp_path)


def test_build_configs_and_count_html_files(tmp_path):
    html_dir = tmp_path / "docs"
    (html_dir / "sub").mkdir(parents=True)
    (html_dir / "a.html").write_text("<html></html>")
    (html_dir / "sub" / "b.HTM").write_text("<html></html>")
    (html_dir / "ignore.txt").write_text("hi")
    assert count_html_files(html_dir) == 2

    ext_cfg = build_extraction_config_dict(
        html_dir=html_dir,
        project_name="My Docs",
        output_dir=tmp_path / "out",
        doc_category="dev",
        embedding_model="ibm-granite/granite-embedding-97m-multilingual-r2",
        url_for_sources_citation="https://docs.example.com",
    )
    assert ext_cfg["project_name"] == "My_Docs"
    assert "dev_path" in ext_cfg["modules"]["My_Docs"]
    assert ext_cfg["modules"]["My_Docs"]["url_for_sources_citation"] == "https://docs.example.com"

    info = CorpusInfo("My Docs", tmp_path / "chromadb", "my_col", "all-MiniLM-L6-v2", 10)
    prof = LauncherProfile(
        rag=RagSettings(k_standard=30, top_n_after_rerank=10, hyde_enabled=True, temperature=0.2, max_tokens=3000),
        agentic=AgenticSettings(max_steps=12, max_chars_per_page=6000),
    )
    bot_cfg = build_chatbot_config_dict(info, prof)
    assert bot_cfg["project_name"] == "My_Docs"
    assert bot_cfg["collection_name"] == "my_col"
    assert bot_cfg["k_standard"] == 30
    assert bot_cfg["top_n_after_rerank"] == 10
    assert bot_cfg["hyde_enabled"] is True
    assert bot_cfg["temperature"] == 0.2
    assert bot_cfg["max_tokens"] == 3000
    assert bot_cfg["agentic"]["max_steps"] == 12
    assert bot_cfg["agentic"]["max_chars_per_page"] == 6000
    assert bot_cfg["embedding"]["model"] == "all-MiniLM-L6-v2"


def test_profile_rag_agentic_roundtrip_and_save_defaults_callback(tmp_path):
    p = tmp_path / "profile.json"
    # Backwards-compat: old profile.json without rag/agentic keys loads cleanly with defaults
    p.write_text(json.dumps({"llm": {"model": "old-model"}}), encoding="utf-8")
    loaded_old = load_profile(p)
    assert loaded_old.rag.k_standard == 40
    assert loaded_old.rag.bm25_enabled is True
    assert loaded_old.rag.hyde_enabled is False
    assert loaded_old.agentic.max_steps == 20

    cb = make_save_defaults_callback(loaded_old, save_fn=lambda prof: save_profile(prof, p))
    msg = cb({
        "search_depth": 50,
        "deep_dive": False,
        "top_n": 12,
        "bm25_enabled": False,
        "reranker_enabled": True,
        "hyde_enabled": None,  # disabled at startup -> must not overwrite
        "temperature": 0.2,
        "max_tokens": 3500,
        "max_steps": 14,
        "max_chars_per_page": 10000,
    })
    assert str(p) in msg

    reloaded = load_profile(p)
    assert reloaded.rag.k_standard == 50
    assert reloaded.rag.k_deep_dive == 60  # untouched because deep_dive=False
    assert reloaded.rag.top_n_after_rerank == 12
    assert reloaded.rag.bm25_enabled is False
    assert reloaded.reranker.enabled is True
    assert reloaded.rag.temperature == 0.2
    assert reloaded.rag.max_tokens == 3500
    assert reloaded.agentic.max_steps == 14
    assert reloaded.agentic.max_chars_per_page == 10000

    # Deep Dive search_depth updates k_deep_dive without touching k_standard
    cb({"search_depth": 75, "deep_dive": True})
    reloaded2 = load_profile(p)
    assert reloaded2.rag.k_standard == 50
    assert reloaded2.rag.k_deep_dive == 75


# ---------------------------------------------------------------------------
# cli.py
# ---------------------------------------------------------------------------


def test_cli_quit_and_settings_flow(tmp_path, monkeypatch):
    prof_path = tmp_path / "profile.json"
    monkeypatch.setenv("RAG_LAUNCHER_PROFILE", str(prof_path))

    assert cli_main(input_fn=lambda _: "q", print_fn=lambda _: None) == 0

    prof = LauncherProfile()
    inputs = iter([
        "http://new-llm/v1",  # base_url
        "llama3",             # model
        "none",               # ssl_cert_file
        "n",                  # reranker enabled
        "all-MiniLM-L6-v2",   # default_embedding_model
        "auto",               # hf_cache_dir
        "none",               # default_dbs_dir
        "n",                  # advanced RAG/Agentic defaults
    ])
    flow_settings(
        prof,
        input_fn=lambda _: next(inputs),
        secret_fn=lambda _: "sk-new-9999",
        print_fn=lambda _: None,
        save_fn=lambda p: save_profile(p, prof_path),
    )
    reloaded = load_profile(prof_path)
    assert reloaded.llm.base_url == "http://new-llm/v1"
    assert reloaded.llm.model == "llama3"
    assert reloaded.llm.api_key == "sk-new-9999"
    assert reloaded.reranker.enabled is False
    assert reloaded.default_embedding_model == "all-MiniLM-L6-v2"

    # Also test enabling the advanced RAG / Agentic sub-prompts
    adv_inputs = iter([
        "",       # keep base_url
        "",       # keep model
        "",       # keep ssl_cert_file
        "n",      # keep reranker disabled
        "",       # keep default_embedding_model
        "",       # keep hf_cache_dir
        "",       # keep default_dbs_dir
        "y",      # configure advanced RAG / Agentic defaults
        "55",     # k_standard
        "70",     # k_deep_dive
        "12",     # top_n_after_rerank
        "y",      # bm25_enabled
        "n",      # title_boost_enabled
        "y",      # hyde_enabled
        "0.2",    # temperature
        "3000",   # max_tokens
        "15",     # agentic max_steps
        "12000",  # agentic max_chars_per_page
    ])
    flow_settings(
        reloaded,
        input_fn=lambda _: next(adv_inputs),
        secret_fn=lambda _: "",
        print_fn=lambda _: None,
        save_fn=lambda p: save_profile(p, prof_path),
    )
    reloaded_adv = load_profile(prof_path)
    assert reloaded_adv.rag.k_standard == 55
    assert reloaded_adv.rag.k_deep_dive == 70
    assert reloaded_adv.rag.top_n_after_rerank == 12
    assert reloaded_adv.rag.bm25_enabled is True
    assert reloaded_adv.rag.title_boost_enabled is False
    assert reloaded_adv.rag.hyde_enabled is True
    assert reloaded_adv.rag.temperature == 0.2
    assert reloaded_adv.rag.max_tokens == 3000
    assert reloaded_adv.agentic.max_steps == 15
    assert reloaded_adv.agentic.max_chars_per_page == 12000


def test_inspect_chromadb_then_langchain_chroma_no_settings_collision(tmp_path, monkeypatch):
    """Regression: inspecting a ChromaDB must not poison SharedSystemClient for langchain_chroma."""
    from langchain_chroma import Chroma

    db_dir = tmp_path / "proj" / "chromadb"
    _create_temp_chromadb(db_dir, "proj_documentation", "all-MiniLM-L6-v2", 2)

    info = inspect_chromadb(db_dir)
    assert info.chunk_count == 2

    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    vs = Chroma(persist_directory=str(db_dir), collection_name=info.collection_name)
    assert vs._collection.count() == 2


def test_apply_hf_home_updates_imported_huggingface_hub_constants(tmp_path, monkeypatch):
    """Regression: switching HF_HOME mid-process must update already-imported huggingface_hub.constants."""
    import huggingface_hub.constants as hfc
    from launcher.models import apply_hf_home, normalize_hf_home_dir

    saved_home = hfc.HF_HOME
    saved_hub = hfc.HF_HUB_CACHE
    saved_offline = hfc.HF_HUB_OFFLINE
    try:
        new_hf = tmp_path / "real_hf"
        (new_hf / "hub" / "models--foo--bar").mkdir(parents=True)

        # Passing `<hf_home>/hub` normalizes to `<hf_home>`
        assert normalize_hf_home_dir(new_hf / "hub") == new_hf.resolve()

        apply_hf_home(new_hf / "hub", offline=True)
        assert os.environ["HF_HOME"] == str(new_hf.resolve())
        assert os.environ["HF_HUB_CACHE"] == str((new_hf / "hub").resolve())
        assert hfc.HF_HOME == str(new_hf.resolve())
        assert hfc.HF_HUB_CACHE == str((new_hf / "hub").resolve())
        assert hfc.HF_HUB_OFFLINE is True
    finally:
        hfc.HF_HOME = saved_home
        hfc.HF_HUB_CACHE = saved_hub
        hfc.HF_HUB_OFFLINE = saved_offline


# ---------------------------------------------------------------------------
# run-container.sh
# ---------------------------------------------------------------------------


def _run_container_with_fake_engine(tmp_path: Path, args: list[str]):
    """Run run-container.sh against a fake container engine that prints its argv."""
    import subprocess

    fake_engine = tmp_path / "fake-engine"
    fake_engine.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "image" ]]; then exit 0; fi\n'
        'printf "%s\\n" "$@"\n',
        encoding="utf-8",
    )
    fake_engine.chmod(0o755)

    env = os.environ.copy()
    env["CONTAINER_ENGINE"] = str(fake_engine)
    env["SELINUX_RELABEL"] = "0"

    script = Path(__file__).resolve().parent.parent / "run-container.sh"
    return subprocess.run(
        ["bash", str(script), "--data", str(tmp_path / "data"), "--hf-cache", str(tmp_path / "hf"), *args],
        capture_output=True,
        text=True,
        env=env,
    )


def test_run_container_default_and_single_mounts(tmp_path):
    res = _run_container_with_fake_engine(tmp_path, [])
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert f"{(tmp_path / 'data' / 'docs').resolve()}:/data/docs" in lines
    assert f"{(tmp_path / 'data' / 'dbs').resolve()}:/data/dbs" in lines

    single_docs = tmp_path / "all_docs"
    single_dbs = tmp_path / "all_dbs"
    res2 = _run_container_with_fake_engine(
        tmp_path, ["--docs", str(single_docs), "--dbs", str(single_dbs)]
    )
    assert res2.returncode == 0, res2.stderr
    lines2 = res2.stdout.splitlines()
    assert f"{single_docs.resolve()}:/data/docs" in lines2
    assert f"{single_dbs.resolve()}:/data/dbs" in lines2


def test_run_container_repeatable_and_named_mounts(tmp_path):
    shaper_docs = tmp_path / "opt" / "shaper" / "html"
    tc_docs = tmp_path / "mnt" / "tc_help"
    db_a = tmp_path / "dbs_a"
    db_b = tmp_path / "dbs_b"

    res = _run_container_with_fake_engine(
        tmp_path,
        [
            "--docs", f"shaper={shaper_docs}",
            "--docs", str(tc_docs),
            "--dbs", str(db_a),
            "--dbs", f"custom={db_b}",
        ],
    )
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert f"{shaper_docs.resolve()}:/data/docs/shaper" in lines
    assert f"{tc_docs.resolve()}:/data/docs/tc_help" in lines
    assert f"{db_a.resolve()}:/data/dbs/dbs_a" in lines
    assert f"{db_b.resolve()}:/data/dbs/custom" in lines


def test_run_container_duplicate_mount_name_errors(tmp_path):
    d1 = tmp_path / "a" / "html"
    d2 = tmp_path / "b" / "html"
    res = _run_container_with_fake_engine(tmp_path, ["--docs", str(d1), "--docs", str(d2)])
    assert res.returncode != 0
    assert "duplicate mount name 'html'" in res.stderr
    assert "--docs <name>=<dir>" in res.stderr


def test_run_container_invalid_mount_name_errors(tmp_path):
    d1 = tmp_path / "docs1"
    res = _run_container_with_fake_engine(tmp_path, ["--docs", f"bad/name={d1}"])
    assert res.returncode != 0
    assert "invalid mount name" in res.stderr


def test_run_chat_terminal_calls_run_interactive(monkeypatch, tmp_path):
    """Regression: terminal interface must call TerminalUI.run_interactive(), not .run()."""
    import sys
    from launcher.runner import REPO_ROOT, run_chat

    chatbot_dir = str(REPO_ROOT / "chatbot")
    if chatbot_dir not in sys.path:
        sys.path.insert(0, chatbot_dir)

    import core.corpus_manager as cm_mod
    import ui.terminal as term_mod

    fake_bot = MagicMock()
    fake_agentic = MagicMock()

    class FakeManager:
        default_corpus = "shaper"

        def __init__(self, specs, preload_first=True):
            self.specs = specs

        def get(self, name):
            return fake_bot, fake_agentic

    called = {}

    class FakeTerminalUI:
        def __init__(self, bot, agentic_chatbot=None):
            called["bot"] = bot
            called["agentic"] = agentic_chatbot

        def run_interactive(self):
            called["run_interactive"] = True

    monkeypatch.setattr(cm_mod, "CorpusManager", FakeManager)
    monkeypatch.setattr(term_mod, "TerminalUI", FakeTerminalUI)

    corpus = CorpusInfo(
        name="shaper",
        chromadb_path=tmp_path / "shaper" / "chromadb",
        collection_name="shaper_documentation",
        embedding_model="ibm-granite/granite-embedding-97m-multilingual-r2",
        chunk_count=10,
    )
    run_chat([corpus], LauncherProfile(), tmp_path / "hf", interface="terminal")
    assert called == {"bot": fake_bot, "agentic": fake_agentic, "run_interactive": True}


# ---------------------------------------------------------------------------
# ui.py & CLI navigation / shortcuts
# ---------------------------------------------------------------------------


def test_theme_color_auto_disable_and_logo(monkeypatch):
    import io
    from launcher.ui import RAGLIB_LOGO, Theme, should_use_color

    class FakeTTY(io.StringIO):
        def isatty(self):
            return True

    class FakeNonTTY(io.StringIO):
        def isatty(self):
            return False

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert should_use_color(FakeTTY()) is True
    assert should_use_color(FakeNonTTY()) is False

    monkeypatch.setenv("NO_COLOR", "1")
    assert should_use_color(FakeTTY()) is False

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert should_use_color(FakeTTY()) is False

    plain = Theme(use_color=False)
    assert "\033[" not in plain.banner()
    assert RAGLIB_LOGO in plain.banner()
    assert "\033[" not in plain.section("Test")
    assert plain.badge("cached", style="ok") == "[cached]"

    colored = Theme(use_color=True)
    assert "\033[" in colored.banner()
    assert RAGLIB_LOGO in colored.banner()
    assert "\033[" in colored.badge("cached", style="ok")


def test_cli_startup_banner_and_status_summary(tmp_path, monkeypatch):
    from launcher.ui import RAGLIB_LOGO

    prof_path = tmp_path / "profile.json"
    monkeypatch.setenv("RAG_LAUNCHER_PROFILE", str(prof_path))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))

    prof = LauncherProfile(
        llm=LLMSettings(base_url="http://localhost:11434/v1", model="gemma4:31b"),
        default_dbs_dir=str(tmp_path / "dbs"),
    )
    save_profile(prof, prof_path)

    lines = []
    rc = cli_main(input_fn=lambda _: "q", print_fn=lines.append)
    assert rc == 0
    output = "\n".join(lines)
    assert RAGLIB_LOGO in output
    assert "gemma4:31b @ http://localhost:11434/v1" in output
    assert str(tmp_path / "hf") in output
    assert str(tmp_path / "dbs") in output


def test_cli_back_and_ctrl_c_cancel_return_to_main_menu_without_mutating_profile(tmp_path, monkeypatch):
    prof_path = tmp_path / "profile.json"
    monkeypatch.setenv("RAG_LAUNCHER_PROFILE", str(prof_path))

    initial = LauncherProfile(
        llm=LLMSettings(base_url="http://keep-me/v1", model="keep-model")
    )
    save_profile(initial, prof_path)

    # 1) Enter settings ("5"), type a new base_url, then cancel with ":b" on model prompt.
    # 2) Enter chat ("1"), raise KeyboardInterrupt (Ctrl+C) on ChromaDB path prompt.
    # 3) Quit cleanly ("q").
    events = iter([
        "5",
        "http://should-not-save/v1",
        ":b",
        "1",
        KeyboardInterrupt(),
        "q",
    ])

    def fake_input(_prompt: str) -> str:
        ev = next(events)
        if isinstance(ev, BaseException):
            raise ev
        return ev

    lines = []
    rc = cli_main(input_fn=fake_input, secret_fn=lambda _: "", print_fn=lines.append)
    assert rc == 0
    output = "\n".join(lines)
    assert output.count("Cancelled — returning to main menu.") == 2

    reloaded = load_profile(prof_path)
    assert reloaded.llm.base_url == "http://keep-me/v1"
    assert reloaded.llm.model == "keep-model"


def test_ensure_models_available_cancels_on_b_and_ctrl_c(tmp_path):
    prof = LauncherProfile(hf_cache_dir=str(tmp_path / "hf"))

    res_b = ensure_models_available(
        [("embedding", "org/missing")],
        prof,
        input_fn=lambda _: "b",
        print_fn=lambda _: None,
        find_missing_fn=lambda req, _hf: list(req),
    )
    assert res_b is None

    def raise_ctrl_c(_prompt: str) -> str:
        raise KeyboardInterrupt()

    res_ctrl_c = ensure_models_available(
        [("embedding", "org/missing")],
        prof,
        input_fn=raise_ctrl_c,
        print_fn=lambda _: None,
        find_missing_fn=lambda req, _hf: list(req),
    )
    assert res_ctrl_c is None

