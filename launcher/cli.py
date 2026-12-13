"""
Interactive CLI menu and prompt flows for launch.py.
"""

from datetime import datetime
import getpass
import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from download_models import PROFILES
from .corpus import CorpusInfo, discover_and_inspect
from .models import (
    download_models_subprocess,
    ensure_models_available,
    is_model_cached,
    resolve_hf_home,
)
from .profile import (
    DEFAULT_EMBEDDING_MODEL,
    LLMSettings,
    LauncherProfile,
    effective_llm,
    is_running_in_container,
    load_profile,
    mask_secret,
    save_profile,
)
from .runner import (
    count_html_files,
    run_chat,
    run_evaluation,
    run_extraction,
    sanitize_project_name,
)


def _prompt_with_default(
    label: str,
    default: Optional[str],
    *,
    input_fn: Callable[[str], str] = input,
) -> str:
    suffix = f" [{default}]" if default else ""
    val = input_fn(f"{label}{suffix}: ").strip()
    return val if val else (default or "")


def _prompt_secret(
    label: str,
    current: Optional[str],
    *,
    secret_fn: Callable[[str], str] = getpass.getpass,
) -> str:
    shown = mask_secret(current)
    val = secret_fn(f"{label} [{shown}] (Enter to keep): ").strip()
    return val if val else (current or "")


def _default_dbs_hint(profile: LauncherProfile) -> Optional[str]:
    if profile.default_dbs_dir:
        return profile.default_dbs_dir
    if Path("/data/dbs").is_dir():
        return "/data/dbs"
    return None


def _ensure_llm_configured(
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
) -> LLMSettings:
    """Prompt for missing LLM fields if needed, returning effective LLM settings."""
    llm = effective_llm(profile)
    changed = False
    if not llm.base_url:
        profile.llm.base_url = _prompt_with_default(
            "LLM base URL", "http://localhost:11434/v1", input_fn=input_fn
        )
        changed = True
    if not llm.model:
        profile.llm.model = _prompt_with_default(
            "LLM model", "gemma4:31b", input_fn=input_fn
        )
        changed = True
    if changed:
        save_fn(profile)
        llm = effective_llm(profile)
        print_fn("Saved LLM settings to profile.")
    return llm


def _select_corpora(
    corpora: List[CorpusInfo],
    *,
    allow_multiple: bool = True,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> List[CorpusInfo]:
    if len(corpora) == 1:
        c = corpora[0]
        emb = c.embedding_model or "unknown"
        print_fn(f"Found 1 ChromaDB: {c.name} ({c.chunk_count:,} chunks, {emb})")
        return corpora

    print_fn(f"\nFound {len(corpora)} ChromaDB(s):")
    for idx, c in enumerate(corpora, 1):
        emb = c.embedding_model or "unknown"
        print_fn(f"  [{idx}] {c.name} ({c.chunk_count:,} chunks, {emb})")

    if allow_multiple:
        raw = _prompt_with_default(
            "Select corpora (comma-separated numbers, or 'all')",
            "all",
            input_fn=input_fn,
        ).lower()
        if raw in ("all", "*"):
            return corpora
        selected: List[CorpusInfo] = []
        for token in raw.split(","):
            token = token.strip()
            if token.isdigit():
                i = int(token)
                if 1 <= i <= len(corpora) and corpora[i - 1] not in selected:
                    selected.append(corpora[i - 1])
        return selected

    raw = _prompt_with_default("Select corpus number", "1", input_fn=input_fn)
    if raw.isdigit() and 1 <= int(raw) <= len(corpora):
        return [corpora[int(raw) - 1]]
    return []


def _resolve_corpus_embeddings(
    corpora: List[CorpusInfo],
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> dict:
    """Resolve embedding model per corpus, prompting only when Chroma metadata lacks it."""
    overrides = {}
    for c in corpora:
        if c.embedding_model:
            overrides[c.name] = c.embedding_model
        else:
            print_fn(
                f"Warning: '{c.name}' has no embedding_model metadata; "
                f"using/confirming embedding model."
            )
            overrides[c.name] = _prompt_with_default(
                f"Embedding model for {c.name}",
                profile.default_embedding_model,
                input_fn=input_fn,
            )
    return overrides


def _required_models_for_corpora(
    corpora: List[CorpusInfo],
    embedding_overrides: dict,
    profile: LauncherProfile,
) -> List[Tuple[str, str]]:
    required: List[Tuple[str, str]] = []
    for c in corpora:
        required.append(("embedding", embedding_overrides[c.name]))
    if profile.reranker.enabled and profile.reranker.model:
        required.append(("reranker", profile.reranker.model))
    return required


def flow_chat(
    profile: LauncherProfile,
    *,
    initial_path: Optional[str] = None,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
) -> None:
    print_fn("\n--- Launch Chatbot ---")
    raw_path = initial_path or _prompt_with_default(
        "ChromaDB path(s) (comma-separated) or parent directory",
        _default_dbs_hint(profile),
        input_fn=input_fn,
    )
    if not raw_path:
        print_fn("No ChromaDB path provided.")
        return

    corpora = discover_and_inspect(raw_path)
    if not corpora:
        print_fn(f"No ChromaDBs (chroma.sqlite3) found at: {raw_path}")
        return

    selected = _select_corpora(corpora, allow_multiple=True, input_fn=input_fn, print_fn=print_fn)
    if not selected:
        print_fn("No corpora selected.")
        return

    _ensure_llm_configured(
        profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, save_fn=save_fn
    )
    emb_overrides = _resolve_corpus_embeddings(selected, profile, input_fn=input_fn, print_fn=print_fn)
    required = _required_models_for_corpora(selected, emb_overrides, profile)

    hf_home = ensure_models_available(
        required, profile, input_fn=input_fn, print_fn=print_fn, save_fn=save_fn
    )
    if hf_home is None:
        print_fn("Cancelled.")
        return

    iface = _prompt_with_default("Interface (web / terminal)", "web", input_fn=input_fn).lower()
    if iface.startswith("t"):
        if len(selected) > 1:
            print_fn("Terminal UI supports one corpus at a time. Pick one:")
            chosen = _select_corpora(selected, allow_multiple=False, input_fn=input_fn, print_fn=print_fn)
            if not chosen:
                return
            selected = chosen
        run_chat(selected, profile, hf_home, interface="terminal", embedding_overrides=emb_overrides)
        return

    default_port = os.environ.get("GRADIO_SERVER_PORT", "7860")
    port_str = _prompt_with_default("Web UI port", default_port, input_fn=input_fn)
    port = int(port_str) if port_str.isdigit() else 7860
    default_host = os.environ.get("GRADIO_SERVER_NAME") or (
        "0.0.0.0" if is_running_in_container() else "127.0.0.1"
    )

    docs_dirs = _resolve_local_docs_dirs(
        selected, profile, input_fn=input_fn, print_fn=print_fn, save_fn=save_fn
    )
    run_chat(
        selected,
        profile,
        hf_home,
        interface="web",
        port=port,
        host=default_host,
        embedding_overrides=emb_overrides,
        docs_dirs=docs_dirs,
    )


def _resolve_local_docs_dirs(
    corpora: List[CorpusInfo],
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
) -> dict:
    """Resolve optional local HTML docs folders per corpus for clickable source links."""
    resolved = {}
    changed = False
    for c in corpora:
        saved = profile.docs_dirs.get(c.name)
        container_cand = Path("/data/docs") / c.name
        default_dir = saved or (str(container_cand) if container_cand.is_dir() else "")

        raw = _prompt_with_default(
            f"Optional local HTML docs folder for '{c.name}' (Enter to skip/keep, 'none' to clear)",
            default_dir,
            input_fn=input_fn,
        )
        if raw.lower() == "none":
            if c.name in profile.docs_dirs:
                profile.docs_dirs.pop(c.name, None)
                changed = True
            continue
        if not raw:
            continue
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            resolved[c.name] = str(p)
            if profile.docs_dirs.get(c.name) != str(p):
                profile.docs_dirs[c.name] = str(p)
                changed = True
        else:
            print_fn(f"Directory not found (skipping HTML mount for '{c.name}'): {p}")

    if changed:
        save_fn(profile)
    return resolved


def flow_extract(
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
) -> None:
    print_fn("\n--- Extract HTML Documentation ---")
    default_docs = "/data/docs" if Path("/data/docs").is_dir() else None
    raw_html = _prompt_with_default("HTML documentation folder", default_docs, input_fn=input_fn)
    if not raw_html:
        print_fn("No folder provided.")
        return

    html_dir = Path(raw_html).expanduser().resolve()
    n_files = count_html_files(html_dir)
    if n_files == 0:
        print_fn(f"No .html/.htm files found in: {html_dir}")
        return
    print_fn(f"Found {n_files:,} HTML file(s) in {html_dir}.")

    default_name = sanitize_project_name(html_dir.name)
    project_name = sanitize_project_name(
        _prompt_with_default("Corpus / project name", default_name, input_fn=input_fn)
    )

    dbs_hint = _default_dbs_hint(profile)
    default_out = (
        str(Path(dbs_hint) / project_name)
        if dbs_hint
        else str(Path.cwd() / f"{project_name}_extracted")
    )
    output_dir = Path(_prompt_with_default("Output directory", default_out, input_fn=input_fn))

    doc_category = _prompt_with_default(
        "Doc category (user / dev / methodology)", "user", input_fn=input_fn
    ).lower()
    if doc_category not in ("user", "dev", "methodology"):
        doc_category = "user"

    base_url = _prompt_with_default(
        "Optional base URL for source citations (Enter to skip)", "", input_fn=input_fn
    ) or None

    print_fn("\nEmbedding model presets:")
    print_fn(f"  [1] Granite R2 multilingual 32K ({DEFAULT_EMBEDDING_MODEL})")
    print_fn("  [2] MiniLM fast English (sentence-transformers/all-MiniLM-L6-v2)")
    print_fn("  [3] Custom Hugging Face repo ID")
    emb_choice = _prompt_with_default("Choose [1-3]", "1", input_fn=input_fn)
    if emb_choice == "2":
        emb_model = "sentence-transformers/all-MiniLM-L6-v2"
    elif emb_choice == "3":
        emb_model = _prompt_with_default(
            "Custom embedding model ID", profile.default_embedding_model, input_fn=input_fn
        )
    else:
        emb_model = profile.default_embedding_model

    hf_home = ensure_models_available(
        [("embedding", emb_model)],
        profile,
        input_fn=input_fn,
        print_fn=print_fn,
        save_fn=save_fn,
    )
    if hf_home is None:
        print_fn("Cancelled.")
        return

    print_fn(f"\nStarting extraction into {output_dir} ...")
    rc, chromadb_path = run_extraction(
        html_dir=html_dir,
        project_name=project_name,
        output_dir=output_dir,
        doc_category=doc_category,
        embedding_model=emb_model,
        hf_home=hf_home,
        url_for_sources_citation=base_url,
    )
    if rc != 0:
        print_fn(f"Extraction failed with exit code {rc}.")
        return

    print_fn(f"\nExtraction complete! ChromaDB ready at: {chromadb_path}")
    profile.docs_dirs[project_name] = str(html_dir)
    save_fn(profile)
    jump = _prompt_with_default("Launch Chat with this ChromaDB now? (y/N)", "n", input_fn=input_fn)
    if jump.lower() in ("y", "yes"):
        flow_chat(
            profile,
            initial_path=str(chromadb_path),
            input_fn=input_fn,
            secret_fn=secret_fn,
            print_fn=print_fn,
            save_fn=save_fn,
        )


def flow_evaluate(
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
) -> None:
    print_fn("\n--- Evaluate Chatbot with Q/A Dataset ---")
    raw_path = _prompt_with_default(
        "ChromaDB path or parent directory",
        _default_dbs_hint(profile),
        input_fn=input_fn,
    )
    if not raw_path:
        print_fn("No ChromaDB path provided.")
        return

    corpora = discover_and_inspect(raw_path)
    if not corpora:
        print_fn(f"No ChromaDBs found at: {raw_path}")
        return

    selected = _select_corpora(corpora, allow_multiple=False, input_fn=input_fn, print_fn=print_fn)
    if not selected:
        print_fn("No corpus selected.")
        return
    corpus = selected[0]

    raw_ds = _prompt_with_default("Q/A dataset JSON path", None, input_fn=input_fn)
    if not raw_ds:
        print_fn("No dataset path provided.")
        return
    dataset_path = Path(raw_ds).expanduser().resolve()
    if not dataset_path.is_file():
        print_fn(f"Dataset file not found: {dataset_path}")
        return

    mode = _prompt_with_default("Mode (rag / agentic)", "rag", input_fn=input_fn).lower()
    if mode not in ("rag", "agentic", "no-rag"):
        mode = "rag"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_out_dir = Path("/data") if is_running_in_container() and Path("/data").is_dir() else Path.cwd()
    default_out = str(default_out_dir / f"results_{sanitize_project_name(corpus.name)}_{mode}_{ts}.json")
    output_path = Path(_prompt_with_default("Output results JSON path", default_out, input_fn=input_fn))

    limit_raw = _prompt_with_default("Question limit (Enter for all)", "", input_fn=input_fn)
    limit = int(limit_raw) if limit_raw.isdigit() else None

    workers_raw = _prompt_with_default("Worker threads", "1", input_fn=input_fn)
    workers = int(workers_raw) if workers_raw.isdigit() else 1

    timeout_raw = _prompt_with_default("Per-question timeout (seconds)", "240", input_fn=input_fn)
    timeout = int(timeout_raw) if timeout_raw.isdigit() else 240

    chat_llm = _ensure_llm_configured(
        profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, save_fn=save_fn
    )

    use_same = _prompt_with_default(
        "Use same LLM as judge? (Y/n)", "y" if profile.judge_llm is None else "n", input_fn=input_fn
    ).lower()
    if use_same in ("y", "yes"):
        judge_llm = chat_llm
    else:
        base_judge = profile.judge_llm or chat_llm
        judge_llm = LLMSettings(
            base_url=_prompt_with_default("Judge LLM base URL", base_judge.base_url, input_fn=input_fn),
            model=_prompt_with_default("Judge LLM model", base_judge.model, input_fn=input_fn),
            api_key=_prompt_secret("Judge LLM API key", base_judge.api_key, secret_fn=secret_fn),
            ssl_cert_file=(
                _prompt_with_default(
                    "Judge LLM SSL cert file (Enter for none)",
                    base_judge.ssl_cert_file or "",
                    input_fn=input_fn,
                )
                or None
            ),
        )
        profile.judge_llm = judge_llm
        save_fn(profile)

    emb_overrides = _resolve_corpus_embeddings([corpus], profile, input_fn=input_fn, print_fn=print_fn)
    required = _required_models_for_corpora([corpus], emb_overrides, profile)
    hf_home = ensure_models_available(
        required, profile, input_fn=input_fn, print_fn=print_fn, save_fn=save_fn
    )
    if hf_home is None:
        print_fn("Cancelled.")
        return

    print_fn(f"\nStarting evaluation ({mode}) -> {output_path} ...")
    rc = run_evaluation(
        corpus=corpus,
        dataset_path=dataset_path,
        profile=profile,
        hf_home=hf_home,
        mode=mode,
        output_path=output_path,
        judge_llm=judge_llm,
        limit=limit,
        workers=workers,
        timeout=timeout,
        embedding_model=emb_overrides[corpus.name],
    )
    if rc == 0:
        print_fn(f"\nEvaluation finished. Results saved to: {output_path}")
    else:
        print_fn(f"\nEvaluation exited with code {rc}.")


def flow_models(
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
) -> None:
    while True:
        hf_home = resolve_hf_home(profile)
        print_fn(f"\n--- Download / Manage Local Models ---")
        print_fn(f"Active HF_HOME: {hf_home}")
        print_fn("\nBuilt-in profiles:")
        for name, info in PROFILES.items():
            emb_ok = "cached" if is_model_cached(info["embedding"], hf_home) else "missing"
            rer_ok = "cached" if is_model_cached(info["reranker"], hf_home) else "missing"
            print_fn(f"  - {name}: {info['description']}")
            print_fn(f"      embedding: {info['embedding']} [{emb_ok}]")
            print_fn(f"      reranker : {info['reranker']} [{rer_ok}]")

        print_fn("\nActions:")
        print_fn("  [1] Download a built-in profile")
        print_fn("  [2] Download a specific embedding or reranker repo ID")
        print_fn("  [3] Change HF_HOME cache directory")
        print_fn("  [b] Back to main menu")

        choice = input_fn("Select: ").strip().lower()
        if choice == "1":
            prof_name = _prompt_with_default(
                f"Profile name ({'/'.join(PROFILES.keys())})", "recommended", input_fn=input_fn
            )
            if prof_name not in PROFILES:
                print_fn(f"Unknown profile: {prof_name}")
                continue
            download_models_subprocess(
                [],
                hf_home,
                profile_name=prof_name,
                llm_ssl_cert_file=profile.llm.ssl_cert_file,
            )
        elif choice == "2":
            role = _prompt_with_default("Role (embedding / reranker)", "embedding", input_fn=input_fn).lower()
            repo_id = _prompt_with_default("Hugging Face repo ID", "", input_fn=input_fn)
            if repo_id:
                download_models_subprocess(
                    [(role, repo_id)],
                    hf_home,
                    llm_ssl_cert_file=profile.llm.ssl_cert_file,
                )
        elif choice == "3":
            raw_dir = _prompt_with_default("New HF_HOME directory", str(hf_home), input_fn=input_fn)
            if raw_dir:
                new_dir = str(Path(raw_dir).expanduser().resolve())
                profile.hf_cache_dir = new_dir
                os.environ["HF_HOME"] = new_dir
                save_fn(profile)
                print_fn(f"Saved HF_HOME={new_dir}")
        elif choice in ("b", "q", ""):
            return


def flow_settings(
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
) -> None:
    print_fn("\n--- Configure Settings ---")
    print_fn(f"Current LLM base_url : {profile.llm.base_url}")
    print_fn(f"Current LLM model    : {profile.llm.model}")
    print_fn(f"Current LLM api_key  : {mask_secret(profile.llm.api_key)}")
    print_fn(f"Current SSL cert     : {profile.llm.ssl_cert_file or '(system default)'}")
    print_fn(
        f"Current reranker     : "
        f"{'enabled' if profile.reranker.enabled else 'disabled'} "
        f"({profile.reranker.type}: {profile.reranker.model})"
    )
    print_fn(f"Default embedder     : {profile.default_embedding_model}")
    print_fn(f"HF cache dir         : {profile.hf_cache_dir or '(auto)'}")
    print_fn(f"Default ChromaDB dir : {profile.default_dbs_dir or '(none)'}")
    print_fn("")

    profile.llm.base_url = _prompt_with_default("LLM base URL", profile.llm.base_url, input_fn=input_fn)
    profile.llm.model = _prompt_with_default("LLM model", profile.llm.model, input_fn=input_fn)
    profile.llm.api_key = _prompt_secret("LLM API key", profile.llm.api_key, secret_fn=secret_fn)

    cert = _prompt_with_default(
        "LLM SSL cert file ('none' to clear)",
        profile.llm.ssl_cert_file or "none",
        input_fn=input_fn,
    )
    profile.llm.ssl_cert_file = None if cert.lower() in ("", "none") else cert

    rer_en = _prompt_with_default(
        "Enable reranker? (y/n)", "y" if profile.reranker.enabled else "n", input_fn=input_fn
    ).lower()
    profile.reranker.enabled = rer_en in ("y", "yes", "true", "1")
    if profile.reranker.enabled:
        profile.reranker.type = _prompt_with_default(
            "Reranker type (late_interaction / cross_encoder)",
            profile.reranker.type,
            input_fn=input_fn,
        )
        profile.reranker.model = _prompt_with_default(
            "Reranker model", profile.reranker.model, input_fn=input_fn
        )

    profile.default_embedding_model = _prompt_with_default(
        "Default embedding model", profile.default_embedding_model, input_fn=input_fn
    )

    hf_dir = _prompt_with_default(
        "HF cache dir ('auto' to clear)", profile.hf_cache_dir or "auto", input_fn=input_fn
    )
    profile.hf_cache_dir = None if hf_dir.lower() in ("", "auto") else str(Path(hf_dir).expanduser().resolve())

    dbs_dir = _prompt_with_default(
        "Default ChromaDBs directory ('none' to clear)",
        profile.default_dbs_dir or "none",
        input_fn=input_fn,
    )
    profile.default_dbs_dir = None if dbs_dir.lower() in ("", "none") else str(Path(dbs_dir).expanduser().resolve())

    saved_path = save_fn(profile)
    print_fn(f"Settings saved to {saved_path}")


def main(
    *,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
) -> int:
    profile = load_profile()

    while True:
        print_fn("\n=== Documentation RAG Chatbot Launcher ===")
        print_fn("  [1] Chat with documentation (Web / Terminal)")
        print_fn("  [2] Extract HTML documentation into a ChromaDB")
        print_fn("  [3] Evaluate chatbot with a Q/A dataset")
        print_fn("  [4] Download / manage local models (HF_HOME)")
        print_fn("  [5] Configure settings (LLM, SSL cert, reranker)")
        print_fn("  [q] Quit")

        try:
            choice = input_fn("\nSelect an option [1-5, q]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print_fn("\nBye!")
            return 0

        if choice == "1":
            flow_chat(profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn)
        elif choice == "2":
            flow_extract(profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn)
        elif choice == "3":
            flow_evaluate(profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn)
        elif choice == "4":
            flow_models(profile, input_fn=input_fn, print_fn=print_fn)
        elif choice == "5":
            flow_settings(profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn)
        elif choice in ("q", "quit", "exit"):
            print_fn("Bye!")
            return 0
        else:
            print_fn("Invalid choice. Please enter 1-5 or q.")
