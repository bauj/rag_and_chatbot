"""
Orchestration helpers for Chat, Extraction, and Evaluation launched from launch.py.

IMPORTANT: `chatbot.core.rag_chatbot` sets HF_HUB_OFFLINE=1 at import time, so
all imports of `chatbot.*` stay deferred inside `run_chat()` until after
`ensure_models_available()` has verified/downloaded local models.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Callable, List, Optional, Sequence, Tuple

from .corpus import CorpusInfo
from .models import apply_hf_home
from .profile import (
    LLMSettings,
    LauncherProfile,
    effective_llm,
    is_running_in_container,
    save_profile,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def sanitize_project_name(name: str) -> str:
    """Convert an arbitrary display name into a valid space-free project_name."""
    cleaned = re.sub(r"\s+", "_", name.strip())
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", cleaned)
    return cleaned or "docs"


def count_html_files(html_dir: Path) -> int:
    """Count `.html` and `.htm` files recursively under `html_dir`."""
    root = Path(html_dir).expanduser().resolve()
    if not root.is_dir():
        return 0
    return sum(
        1 for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".html", ".htm")
    )


def build_chatbot_config_dict(
    corpus: CorpusInfo,
    profile: LauncherProfile,
    *,
    embedding_model: Optional[str] = None,
    llm_override: Optional[LLMSettings] = None,
) -> dict:
    """Build a JSON-serializable chatbot config dict for a single corpus."""
    llm = llm_override or effective_llm(profile)
    emb_model = embedding_model or corpus.embedding_model or profile.default_embedding_model
    project_name = sanitize_project_name(corpus.name)

    reranker_dict = None
    if profile.reranker.enabled:
        reranker_dict = {
            "type": profile.reranker.type,
            "model": profile.reranker.model,
        }

    return {
        "project_name": project_name,
        "chromadb_path": str(corpus.chromadb_path),
        "collection_name": corpus.collection_name,
        "llm": {
            "base_url": llm.base_url,
            "model": llm.model,
            "api_key": llm.api_key or "dummy",
            "ssl_cert_file": llm.ssl_cert_file or None,
        },
        "embedding": {
            "type": "local",
            "model": emb_model,
        },
        "reranker": reranker_dict,
        "k_standard": profile.rag.k_standard,
        "k_deep_dive": profile.rag.k_deep_dive,
        "top_n_after_rerank": profile.rag.top_n_after_rerank,
        "bm25_enabled": profile.rag.bm25_enabled,
        "title_boost_enabled": profile.rag.title_boost_enabled,
        "hyde_enabled": profile.rag.hyde_enabled,
        "temperature": profile.rag.temperature,
        "max_tokens": profile.rag.max_tokens,
        "expansion_char_budget": profile.rag.expansion_char_budget,
        "agentic": {
            "max_steps": profile.agentic.max_steps,
            "max_chars_per_page": profile.agentic.max_chars_per_page,
            "section_top_n": profile.agentic.section_top_n,
            "section_char_budget": profile.agentic.section_char_budget,
        },
    }


def build_extraction_config_dict(
    html_dir: Path,
    project_name: str,
    output_dir: Path,
    doc_category: str,
    embedding_model: str,
    *,
    url_for_sources_citation: Optional[str] = None,
) -> dict:
    """Build a JSON-serializable extraction config dict for `process_docs.py`."""
    safe_name = sanitize_project_name(project_name)
    path_key = {
        "user": "user_path",
        "dev": "dev_path",
        "methodology": "methodology_path",
    }.get(doc_category.lower(), "user_path")

    module_entry = {
        "description": f"{safe_name} documentation",
        path_key: str(Path(html_dir).expanduser().resolve()),
    }
    if url_for_sources_citation:
        module_entry["url_for_sources_citation"] = url_for_sources_citation

    return {
        "project_name": safe_name,
        "output_dir": str(Path(output_dir).expanduser().resolve()),
        "use_token_chunking": False,
        "modules": {
            safe_name: module_entry,
        },
        "embedding": {
            "type": "local",
            "model": embedding_model,
        },
    }


def normalize_dataset_file(dataset_path: Path, tmp_dir: Path) -> Path:
    """Accept either the nested evaluator schema or a flat [{question, answer}] list.

    If flat, writes a normalized nested JSON file into `tmp_dir` and returns its path.
    If already nested, returns `dataset_path` unchanged.
    """
    src = Path(dataset_path).expanduser().resolve()
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not data:
        raise ValueError(f"Dataset must be a non-empty JSON list: {src}")

    first = data[0]
    if isinstance(first, dict) and "inputs" in first and "outputs" in first:
        return src

    if isinstance(first, dict) and "question" in first and "answer" in first:
        normalized = []
        for idx, item in enumerate(data):
            if not isinstance(item, dict) or "question" not in item or "answer" not in item:
                raise ValueError(
                    f"Dataset item #{idx + 1} is missing 'question' or 'answer': {src}"
                )
            normalized.append({
                "inputs": {"question": item["question"]},
                "outputs": {"answer": item["answer"]},
            })
        out_path = Path(tmp_dir) / "normalized_dataset.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(normalized, f, ensure_ascii=False, indent=2)
        return out_path

    raise ValueError(
        "Unsupported dataset schema. Expected a JSON list of either "
        "[{'inputs': {'question': ...}, 'outputs': {'answer': ...}}] or "
        "[{'question': ..., 'answer': ...}]."
    )


def make_save_defaults_callback(
    profile: LauncherProfile,
    *,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
) -> Callable[[dict], str]:
    """Return a Gradio callback that persists sidebar control values into `profile.json`."""

    def _save(values: dict) -> str:
        if values.get("search_depth") is not None:
            depth = int(values["search_depth"])
            if values.get("deep_dive"):
                profile.rag.k_deep_dive = depth
            else:
                profile.rag.k_standard = depth
        if values.get("top_n") is not None:
            profile.rag.top_n_after_rerank = int(values["top_n"])
        if values.get("bm25_enabled") is not None:
            profile.rag.bm25_enabled = bool(values["bm25_enabled"])
        if values.get("hyde_enabled") is not None:
            profile.rag.hyde_enabled = bool(values["hyde_enabled"])
        if values.get("reranker_enabled") is not None:
            profile.reranker.enabled = bool(values["reranker_enabled"])
        if values.get("temperature") is not None:
            profile.rag.temperature = float(values["temperature"])
        if values.get("max_tokens") is not None:
            profile.rag.max_tokens = int(values["max_tokens"])
        if values.get("max_steps") is not None:
            profile.agentic.max_steps = int(values["max_steps"])
        if values.get("max_chars_per_page") is not None:
            profile.agentic.max_chars_per_page = int(values["max_chars_per_page"])

        saved_path = save_fn(profile)
        return f"Saved defaults to `{saved_path}`."

    return _save


def run_chat(
    corpora: Sequence[CorpusInfo],
    profile: LauncherProfile,
    hf_home: Path,
    *,
    interface: str = "web",
    port: int = 7860,
    host: Optional[str] = None,
    embedding_overrides: Optional[dict] = None,
    docs_dirs: Optional[dict] = None,
) -> None:
    """Launch WebUI (multi-corpus capable) or TerminalUI for the selected corpora."""
    apply_hf_home(hf_home, offline=True)

    chatbot_dir = str(REPO_ROOT / "chatbot")
    if chatbot_dir not in sys.path:
        sys.path.insert(0, chatbot_dir)

    from core.config import AgenticConfig, ChatbotConfig, EmbeddingConfig, LLMConfig, RerankerConfig
    from core.corpus_manager import CorpusManager, CorpusSpec
    from ui.terminal import TerminalUI
    from ui.web import WebUI

    llm = effective_llm(profile)
    overrides = embedding_overrides or {}

    specs: List[CorpusSpec] = []
    for info in corpora:
        emb_model = overrides.get(info.name) or info.embedding_model or profile.default_embedding_model
        reranker_cfg = (
            RerankerConfig(type=profile.reranker.type, model=profile.reranker.model)
            if profile.reranker.enabled
            else None
        )
        cfg = ChatbotConfig(
            project_name=sanitize_project_name(info.name),
            chromadb_path=str(info.chromadb_path),
            collection_name=info.collection_name,
            llm=LLMConfig(
                base_url=llm.base_url,
                model=llm.model,
                api_key=llm.api_key or "dummy",
                ssl_cert_file=llm.ssl_cert_file or None,
            ),
            embedding=EmbeddingConfig(type="local", model=emb_model),
            reranker=reranker_cfg,
            k_standard=profile.rag.k_standard,
            k_deep_dive=profile.rag.k_deep_dive,
            top_n_after_rerank=profile.rag.top_n_after_rerank,
            bm25_enabled=profile.rag.bm25_enabled,
            title_boost_enabled=profile.rag.title_boost_enabled,
            hyde_enabled=profile.rag.hyde_enabled,
            temperature=profile.rag.temperature,
            max_tokens=profile.rag.max_tokens,
            expansion_char_budget=profile.rag.expansion_char_budget,
            agentic=AgenticConfig(
                max_steps=profile.agentic.max_steps,
                max_chars_per_page=profile.agentic.max_chars_per_page,
                section_top_n=profile.agentic.section_top_n,
                section_char_budget=profile.agentic.section_char_budget,
            ),
        )
        specs.append(CorpusSpec(name=info.name, chromadb_path=str(info.chromadb_path), config=cfg))

    mgr = CorpusManager(specs, preload_first=True)
    first_bot, first_agentic = mgr.get(mgr.default_corpus)

    if interface == "terminal":
        TerminalUI(first_bot, agentic_chatbot=first_agentic).run_interactive()
        return

    server_name = host or os.environ.get("GRADIO_SERVER_NAME") or (
        "0.0.0.0" if is_running_in_container() else "127.0.0.1"
    )
    save_defaults_cb = make_save_defaults_callback(profile)
    WebUI(
        first_bot,
        agentic_chatbot=first_agentic,
        corpus_manager=mgr if len(specs) >= 2 else None,
        docs_dirs=docs_dirs,
        on_save_defaults=save_defaults_cb,
    ).launch(port=port, server_name=server_name)


def run_extraction(
    html_dir: Path,
    project_name: str,
    output_dir: Path,
    doc_category: str,
    embedding_model: str,
    hf_home: Path,
    *,
    url_for_sources_citation: Optional[str] = None,
) -> Tuple[int, Path]:
    """Run `extraction/process_docs.py` via subprocess with a temporary config."""
    out_dir = Path(output_dir).expanduser().resolve()
    cfg_dict = build_extraction_config_dict(
        html_dir=html_dir,
        project_name=project_name,
        output_dir=out_dir,
        doc_category=doc_category,
        embedding_model=embedding_model,
        url_for_sources_citation=url_for_sources_citation,
    )

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_home)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    with tempfile.TemporaryDirectory(prefix="rag_extract_") as tmp_dir:
        tmp_cfg = Path(tmp_dir) / "extraction_config.json"
        tmp_cfg.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "extraction" / "process_docs.py"),
            "--config",
            str(tmp_cfg),
        ]
        rc = subprocess.run(cmd, env=env).returncode

    return rc, out_dir / "chromadb"


def run_evaluation(
    corpus: CorpusInfo,
    dataset_path: Path,
    profile: LauncherProfile,
    hf_home: Path,
    *,
    mode: str = "rag",
    output_path: Path,
    judge_llm: Optional[LLMSettings] = None,
    limit: Optional[int] = None,
    workers: int = 1,
    timeout: int = 240,
    embedding_model: Optional[str] = None,
) -> int:
    """Run `evaluator/base/evaluator.py` via subprocess with temporary configs."""
    chat_llm = effective_llm(profile)
    effective_judge = judge_llm or profile.judge_llm or chat_llm

    bot_cfg = build_chatbot_config_dict(
        corpus,
        profile,
        embedding_model=embedding_model,
        llm_override=chat_llm,
    )
    eval_cfg = {
        "project_name": sanitize_project_name(corpus.name),
        "chatbot_path": str(REPO_ROOT / "chatbot"),
        "extraction_path": str(REPO_ROOT / "extraction"),
        "llm": {
            "base_url": effective_judge.base_url,
            "model": effective_judge.model,
            "api_key": effective_judge.api_key or "dummy",
            "ssl_cert_file": effective_judge.ssl_cert_file or None,
        },
        "evaluator_options": {
            "mode": mode,
            "agentic_mode": mode == "agentic",
        },
    }

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_home)

    with tempfile.TemporaryDirectory(prefix="rag_eval_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        norm_dataset = normalize_dataset_file(dataset_path, tmp_root)

        bot_cfg_path = tmp_root / "chatbot_config.json"
        eval_cfg_path = tmp_root / "evaluator_config.json"
        bot_cfg_path.write_text(json.dumps(bot_cfg, indent=2), encoding="utf-8")
        eval_cfg_path.write_text(json.dumps(eval_cfg, indent=2), encoding="utf-8")

        cmd = [
            sys.executable,
            str(REPO_ROOT / "evaluator" / "base" / "evaluator.py"),
            "--config", str(eval_cfg_path),
            "--chatbot-config", str(bot_cfg_path),
            "--dataset", str(norm_dataset),
            "--output", str(Path(output_path).expanduser().resolve()),
            "--workers", str(workers),
            "--timeout", str(timeout),
        ]
        if limit is not None:
            cmd.extend(["--limit", str(limit)])

        return subprocess.run(cmd, env=env).returncode
