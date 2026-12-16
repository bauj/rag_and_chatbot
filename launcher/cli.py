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
    apply_hf_home,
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
from .ui import BACK_TOKENS, FlowCancelled, MENU_BACK_TOKENS, Theme


def _resolve_theme(theme: Optional[Theme], print_fn: Callable[[str], None]) -> Theme:
    if theme is not None:
        return theme
    return Theme(use_color=False if print_fn is not print else None)


def _prompt_with_default(
    label: str,
    default: Optional[str],
    *,
    input_fn: Callable[[str], str] = input,
    allow_cancel: bool = True,
    theme: Optional[Theme] = None,
) -> str:
    if default:
        default_part = theme.dim(f" [{default}]") if theme else f" [{default}]"
    else:
        default_part = ""
    try:
        val = input_fn(f"{label}{default_part}: ").strip()
    except (KeyboardInterrupt, EOFError) as exc:
        raise FlowCancelled() from exc
    if allow_cancel and val.lower() in BACK_TOKENS:
        raise FlowCancelled()
    return val if val else (default or "")


def _prompt_secret(
    label: str,
    current: Optional[str],
    *,
    secret_fn: Callable[[str], str] = getpass.getpass,
    allow_cancel: bool = True,
    theme: Optional[Theme] = None,
) -> str:
    shown = mask_secret(current)
    hint = f" [{shown}] (Enter to keep)"
    hint_part = theme.dim(hint) if theme else hint
    try:
        val = secret_fn(f"{label}{hint_part}: ").strip()
    except (KeyboardInterrupt, EOFError) as exc:
        raise FlowCancelled() from exc
    if allow_cancel and val.lower() in BACK_TOKENS:
        raise FlowCancelled()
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
    theme: Optional[Theme] = None,
) -> LLMSettings:
    """Prompt for missing LLM fields if needed, returning effective LLM settings."""
    ui = _resolve_theme(theme, print_fn)
    llm = effective_llm(profile)
    new_base_url = profile.llm.base_url
    new_model = profile.llm.model
    changed = False
    if not llm.base_url:
        new_base_url = _prompt_with_default(
            "LLM base URL", "http://localhost:11434/v1", input_fn=input_fn, theme=ui
        )
        changed = True
    if not llm.model:
        new_model = _prompt_with_default(
            "LLM model", "gemma4:31b", input_fn=input_fn, theme=ui
        )
        changed = True
    if changed:
        profile.llm.base_url = new_base_url
        profile.llm.model = new_model
        save_fn(profile)
        llm = effective_llm(profile)
        print_fn(ui.ok("Saved LLM settings to profile."))
    return llm


def _select_corpora(
    corpora: List[CorpusInfo],
    *,
    allow_multiple: bool = True,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    theme: Optional[Theme] = None,
) -> List[CorpusInfo]:
    ui = _resolve_theme(theme, print_fn)
    if len(corpora) == 1:
        c = corpora[0]
        emb = c.embedding_model or "unknown"
        print_fn(f"Found 1 ChromaDB: {ui.bold(c.name)} {ui.dim(f'({c.chunk_count:,} chunks, {emb})')}")
        return corpora

    print_fn(f"\nFound {len(corpora)} ChromaDB(s):")
    for idx, c in enumerate(corpora, 1):
        emb = c.embedding_model or "unknown"
        print_fn(f"  {ui.key(str(idx))} {ui.bold(c.name)} {ui.dim(f'({c.chunk_count:,} chunks, {emb})')}")

    if allow_multiple:
        raw = _prompt_with_default(
            "Select corpora (comma-separated numbers, 'all', or 'b' to go back)",
            "all",
            input_fn=input_fn,
            theme=ui,
        ).lower()
        if raw in MENU_BACK_TOKENS:
            raise FlowCancelled()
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

    raw = _prompt_with_default(
        "Select corpus number (or 'b' to go back)", "1", input_fn=input_fn, theme=ui
    ).lower()
    if raw in MENU_BACK_TOKENS:
        raise FlowCancelled()
    if raw.isdigit() and 1 <= int(raw) <= len(corpora):
        return [corpora[int(raw) - 1]]
    return []


def _resolve_corpus_embeddings(
    corpora: List[CorpusInfo],
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    theme: Optional[Theme] = None,
) -> dict:
    """Resolve embedding model per corpus, prompting only when Chroma metadata lacks it."""
    ui = _resolve_theme(theme, print_fn)
    overrides = {}
    for c in corpora:
        if c.embedding_model:
            overrides[c.name] = c.embedding_model
        else:
            print_fn(
                ui.warn(
                    f"Warning: '{c.name}' has no embedding_model metadata; "
                    f"using/confirming embedding model."
                )
            )
            overrides[c.name] = _prompt_with_default(
                f"Embedding model for {c.name}",
                profile.default_embedding_model,
                input_fn=input_fn,
                theme=ui,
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
    theme: Optional[Theme] = None,
) -> None:
    ui = _resolve_theme(theme, print_fn)
    print_fn(ui.section("Launch Chatbot"))
    raw_path = initial_path or _prompt_with_default(
        "ChromaDB path(s) (comma-separated) or parent directory",
        _default_dbs_hint(profile),
        input_fn=input_fn,
        theme=ui,
    )
    if not raw_path:
        print_fn(ui.warn("No ChromaDB path provided."))
        return

    corpora = discover_and_inspect(raw_path)
    if not corpora:
        print_fn(ui.warn(f"No ChromaDBs (chroma.sqlite3) found at: {raw_path}"))
        return

    selected = _select_corpora(
        corpora, allow_multiple=True, input_fn=input_fn, print_fn=print_fn, theme=ui
    )
    if not selected:
        print_fn(ui.warn("No corpora selected."))
        return

    _ensure_llm_configured(
        profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, save_fn=save_fn, theme=ui
    )
    emb_overrides = _resolve_corpus_embeddings(
        selected, profile, input_fn=input_fn, print_fn=print_fn, theme=ui
    )
    required = _required_models_for_corpora(selected, emb_overrides, profile)

    hf_home = ensure_models_available(
        required, profile, input_fn=input_fn, print_fn=print_fn, save_fn=save_fn, theme=ui
    )
    if hf_home is None:
        print_fn(ui.dim("Cancelled."))
        return

    iface = _prompt_with_default(
        "Interface (web / terminal)", "web", input_fn=input_fn, theme=ui
    ).lower()
    if iface.startswith("t"):
        if len(selected) > 1:
            print_fn("Terminal UI supports one corpus at a time. Pick one:")
            chosen = _select_corpora(
                selected, allow_multiple=False, input_fn=input_fn, print_fn=print_fn, theme=ui
            )
            if not chosen:
                return
            selected = chosen
        run_chat(selected, profile, hf_home, interface="terminal", embedding_overrides=emb_overrides)
        return

    default_port = os.environ.get("GRADIO_SERVER_PORT", "7860")
    port_str = _prompt_with_default("Web UI port", default_port, input_fn=input_fn, theme=ui)
    port = int(port_str) if port_str.isdigit() else 7860
    default_host = os.environ.get("GRADIO_SERVER_NAME") or (
        "0.0.0.0" if is_running_in_container() else "127.0.0.1"
    )

    docs_dirs = _resolve_local_docs_dirs(
        selected, profile, input_fn=input_fn, print_fn=print_fn, save_fn=save_fn, theme=ui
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
    theme: Optional[Theme] = None,
) -> dict:
    """Resolve optional local HTML docs folders per corpus for clickable source links."""
    ui = _resolve_theme(theme, print_fn)
    resolved = {}
    updates = {}
    removals = []
    for c in corpora:
        saved = profile.docs_dirs.get(c.name)
        container_cand = Path("/data/docs") / c.name
        default_dir = saved or (str(container_cand) if container_cand.is_dir() else "")

        raw = _prompt_with_default(
            f"Optional local HTML docs folder for '{c.name}' (Enter to skip/keep, 'none' to clear)",
            default_dir,
            input_fn=input_fn,
            theme=ui,
        )
        if raw.lower() == "none":
            if c.name in profile.docs_dirs:
                removals.append(c.name)
            continue
        if not raw:
            continue
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            resolved[c.name] = str(p)
            if profile.docs_dirs.get(c.name) != str(p):
                updates[c.name] = str(p)
        else:
            print_fn(ui.warn(f"Directory not found (skipping HTML mount for '{c.name}'): {p}"))

    if updates or removals:
        for name in removals:
            profile.docs_dirs.pop(name, None)
        profile.docs_dirs.update(updates)
        save_fn(profile)
    return resolved


def flow_extract(
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
    theme: Optional[Theme] = None,
) -> None:
    ui = _resolve_theme(theme, print_fn)
    print_fn(ui.section("Extract HTML Documentation"))
    default_docs = "/data/docs" if Path("/data/docs").is_dir() else None
    raw_html = _prompt_with_default(
        "HTML documentation folder", default_docs, input_fn=input_fn, theme=ui
    )
    if not raw_html:
        print_fn(ui.warn("No folder provided."))
        return

    html_dir = Path(raw_html).expanduser().resolve()
    n_files = count_html_files(html_dir)
    if n_files == 0:
        print_fn(ui.warn(f"No .html/.htm files found in: {html_dir}"))
        return
    print_fn(ui.ok(f"Found {n_files:,} HTML file(s) in {html_dir}."))

    default_name = sanitize_project_name(html_dir.name)
    project_name = sanitize_project_name(
        _prompt_with_default("Corpus / project name", default_name, input_fn=input_fn, theme=ui)
    )

    dbs_hint = _default_dbs_hint(profile)
    default_out = (
        str(Path(dbs_hint) / project_name)
        if dbs_hint
        else str(Path.cwd() / f"{project_name}_extracted")
    )
    output_dir = Path(_prompt_with_default("Output directory", default_out, input_fn=input_fn, theme=ui))

    doc_category = _prompt_with_default(
        "Doc category (user / dev / methodology)", "user", input_fn=input_fn, theme=ui
    ).lower()
    if doc_category not in ("user", "dev", "methodology"):
        doc_category = "user"

    base_url = (
        _prompt_with_default(
            "Optional base URL for source citations (Enter to skip)", "", input_fn=input_fn, theme=ui
        )
        or None
    )

    print_fn("\nEmbedding model presets:")
    print_fn(f"  {ui.key('1')} Granite R2 multilingual 32K {ui.dim(f'({DEFAULT_EMBEDDING_MODEL})')}")
    print_fn(f"  {ui.key('2')} MiniLM fast English {ui.dim('(sentence-transformers/all-MiniLM-L6-v2)')}")
    print_fn(f"  {ui.key('3')} Custom Hugging Face repo ID")
    emb_choice = _prompt_with_default("Choose [1-3]", "1", input_fn=input_fn, theme=ui).lower()
    if emb_choice in MENU_BACK_TOKENS:
        raise FlowCancelled()
    if emb_choice == "2":
        emb_model = "sentence-transformers/all-MiniLM-L6-v2"
    elif emb_choice == "3":
        emb_model = _prompt_with_default(
            "Custom embedding model ID", profile.default_embedding_model, input_fn=input_fn, theme=ui
        )
    else:
        emb_model = profile.default_embedding_model

    hf_home = ensure_models_available(
        [("embedding", emb_model)],
        profile,
        input_fn=input_fn,
        print_fn=print_fn,
        save_fn=save_fn,
        theme=ui,
    )
    if hf_home is None:
        print_fn(ui.dim("Cancelled."))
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
        print_fn(ui.err(f"Extraction failed with exit code {rc}."))
        return

    print_fn(f"\n{ui.ok('Extraction complete!')} ChromaDB ready at: {chromadb_path}")
    profile.docs_dirs[project_name] = str(html_dir)
    save_fn(profile)
    jump = _prompt_with_default(
        "Launch Chat with this ChromaDB now? (y/N)", "n", input_fn=input_fn, theme=ui
    )
    if jump.lower() in ("y", "yes"):
        flow_chat(
            profile,
            initial_path=str(chromadb_path),
            input_fn=input_fn,
            secret_fn=secret_fn,
            print_fn=print_fn,
            save_fn=save_fn,
            theme=ui,
        )


def flow_evaluate(
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
    theme: Optional[Theme] = None,
) -> None:
    ui = _resolve_theme(theme, print_fn)
    print_fn(ui.section("Evaluate Chatbot with Q/A Dataset"))
    raw_path = _prompt_with_default(
        "ChromaDB path or parent directory",
        _default_dbs_hint(profile),
        input_fn=input_fn,
        theme=ui,
    )
    if not raw_path:
        print_fn(ui.warn("No ChromaDB path provided."))
        return

    corpora = discover_and_inspect(raw_path)
    if not corpora:
        print_fn(ui.warn(f"No ChromaDBs found at: {raw_path}"))
        return

    selected = _select_corpora(
        corpora, allow_multiple=False, input_fn=input_fn, print_fn=print_fn, theme=ui
    )
    if not selected:
        print_fn(ui.warn("No corpus selected."))
        return
    corpus = selected[0]

    raw_ds = _prompt_with_default("Q/A dataset JSON path", None, input_fn=input_fn, theme=ui)
    if not raw_ds:
        print_fn(ui.warn("No dataset path provided."))
        return
    dataset_path = Path(raw_ds).expanduser().resolve()
    if not dataset_path.is_file():
        print_fn(ui.err(f"Dataset file not found: {dataset_path}"))
        return

    mode = _prompt_with_default("Mode (rag / agentic)", "rag", input_fn=input_fn, theme=ui).lower()
    if mode not in ("rag", "agentic", "no-rag"):
        mode = "rag"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_out_dir = Path("/data") if is_running_in_container() and Path("/data").is_dir() else Path.cwd()
    default_out = str(default_out_dir / f"results_{sanitize_project_name(corpus.name)}_{mode}_{ts}.json")
    output_path = Path(_prompt_with_default("Output results JSON path", default_out, input_fn=input_fn, theme=ui))

    limit_raw = _prompt_with_default("Question limit (Enter for all)", "", input_fn=input_fn, theme=ui)
    limit = int(limit_raw) if limit_raw.isdigit() else None

    workers_raw = _prompt_with_default("Worker threads", "1", input_fn=input_fn, theme=ui)
    workers = int(workers_raw) if workers_raw.isdigit() else 1

    timeout_raw = _prompt_with_default("Per-question timeout (seconds)", "240", input_fn=input_fn, theme=ui)
    timeout = int(timeout_raw) if timeout_raw.isdigit() else 240

    chat_llm = _ensure_llm_configured(
        profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, save_fn=save_fn, theme=ui
    )

    use_same = _prompt_with_default(
        "Use same LLM as judge? (Y/n)",
        "y" if profile.judge_llm is None else "n",
        input_fn=input_fn,
        theme=ui,
    ).lower()
    if use_same in ("y", "yes"):
        judge_llm = chat_llm
    else:
        base_judge = profile.judge_llm or chat_llm
        judge_llm = LLMSettings(
            base_url=_prompt_with_default("Judge LLM base URL", base_judge.base_url, input_fn=input_fn, theme=ui),
            model=_prompt_with_default("Judge LLM model", base_judge.model, input_fn=input_fn, theme=ui),
            api_key=_prompt_secret("Judge LLM API key", base_judge.api_key, secret_fn=secret_fn, theme=ui),
            ssl_cert_file=(
                _prompt_with_default(
                    "Judge LLM SSL cert file (Enter for none)",
                    base_judge.ssl_cert_file or "",
                    input_fn=input_fn,
                    theme=ui,
                )
                or None
            ),
        )
        profile.judge_llm = judge_llm
        save_fn(profile)

    emb_overrides = _resolve_corpus_embeddings(
        [corpus], profile, input_fn=input_fn, print_fn=print_fn, theme=ui
    )
    required = _required_models_for_corpora([corpus], emb_overrides, profile)
    hf_home = ensure_models_available(
        required, profile, input_fn=input_fn, print_fn=print_fn, save_fn=save_fn, theme=ui
    )
    if hf_home is None:
        print_fn(ui.dim("Cancelled."))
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
        print_fn(f"\n{ui.ok('Evaluation finished.')} Results saved to: {output_path}")
    else:
        print_fn(f"\n{ui.err(f'Evaluation exited with code {rc}.')}")


def flow_models(
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
    theme: Optional[Theme] = None,
) -> None:
    ui = _resolve_theme(theme, print_fn)
    while True:
        hf_home = resolve_hf_home(profile)
        print_fn(ui.section("Download / Manage Local Models", hint="b or Ctrl+C to return"))
        print_fn(f"  {ui.dim('Active HF_HOME:')} {hf_home}")
        print_fn(f"\n{ui.bold('Built-in profiles:')}")
        for name, info in PROFILES.items():
            emb_cached = is_model_cached(info["embedding"], hf_home)
            rer_cached = is_model_cached(info["reranker"], hf_home)
            emb_badge = ui.badge("cached", style="ok") if emb_cached else ui.badge("missing", style="warn")
            rer_badge = ui.badge("cached", style="ok") if rer_cached else ui.badge("missing", style="warn")
            print_fn(f"  - {ui.bold(name)}: {ui.dim(info['description'])}")
            print_fn(f"      embedding: {info['embedding']} {emb_badge}")
            print_fn(f"      reranker : {info['reranker']} {rer_badge}")

        print_fn(f"\n{ui.bold('Actions:')}")
        print_fn(f"  {ui.key('1')} Download a built-in profile")
        print_fn(f"  {ui.key('2')} Download a specific embedding or reranker repo ID")
        print_fn(f"  {ui.key('3')} Change HF_HOME cache directory")
        print_fn(f"  {ui.key('b')} Back to main menu")

        try:
            choice = input_fn("\nSelect [1-3, b]: ").strip().lower()
        except (KeyboardInterrupt, EOFError) as exc:
            raise FlowCancelled() from exc

        if choice in ("q", "") or choice in MENU_BACK_TOKENS:
            return

        try:
            if choice == "1":
                prof_name = _prompt_with_default(
                    f"Profile name ({'/'.join(PROFILES.keys())})",
                    "recommended",
                    input_fn=input_fn,
                    theme=ui,
                )
                if prof_name not in PROFILES:
                    print_fn(ui.warn(f"Unknown profile: {prof_name}"))
                    continue
                download_models_subprocess(
                    [],
                    hf_home,
                    profile_name=prof_name,
                    llm_ssl_cert_file=profile.llm.ssl_cert_file,
                )
            elif choice == "2":
                role = _prompt_with_default(
                    "Role (embedding / reranker)", "embedding", input_fn=input_fn, theme=ui
                ).lower()
                repo_id = _prompt_with_default("Hugging Face repo ID", "", input_fn=input_fn, theme=ui)
                if repo_id:
                    download_models_subprocess(
                        [(role, repo_id)],
                        hf_home,
                        llm_ssl_cert_file=profile.llm.ssl_cert_file,
                    )
            elif choice == "3":
                raw_dir = _prompt_with_default(
                    "New HF_HOME directory", str(hf_home), input_fn=input_fn, theme=ui
                )
                if raw_dir:
                    resolved_dir = apply_hf_home(Path(raw_dir))
                    profile.hf_cache_dir = str(resolved_dir)
                    save_fn(profile)
                    print_fn(ui.ok(f"Saved HF_HOME={resolved_dir}"))
            else:
                print_fn(ui.warn("Invalid choice. Please enter 1-3 or b."))
        except FlowCancelled:
            print_fn(ui.dim("Cancelled action."))


def flow_settings(
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
    theme: Optional[Theme] = None,
) -> None:
    ui = _resolve_theme(theme, print_fn)
    print_fn(ui.section("Configure Settings"))
    print_fn(f"  {ui.dim('LLM base_url        :')} {profile.llm.base_url}")
    print_fn(f"  {ui.dim('LLM model           :')} {profile.llm.model}")
    print_fn(f"  {ui.dim('LLM api_key         :')} {mask_secret(profile.llm.api_key)}")
    print_fn(f"  {ui.dim('SSL cert            :')} {profile.llm.ssl_cert_file or '(system default)'}")
    print_fn(
        f"  {ui.dim('Reranker            :')} "
        f"{ui.ok('enabled') if profile.reranker.enabled else ui.dim('disabled')} "
        f"({profile.reranker.type}: {profile.reranker.model})"
    )
    print_fn(f"  {ui.dim('Default embedder    :')} {profile.default_embedding_model}")
    print_fn(f"  {ui.dim('HF cache dir        :')} {profile.hf_cache_dir or '(auto)'}")
    print_fn(f"  {ui.dim('Default ChromaDB dir:')} {profile.default_dbs_dir or '(none)'}")
    print_fn(
        f"  {ui.dim('RAG defaults        :')} "
        f"k={profile.rag.k_standard}/{profile.rag.k_deep_dive}, "
        f"top_n={profile.rag.top_n_after_rerank}, "
        f"bm25={'on' if profile.rag.bm25_enabled else 'off'}, "
        f"title_boost={'on' if profile.rag.title_boost_enabled else 'off'}, "
        f"hyde={'on' if profile.rag.hyde_enabled else 'off'}, "
        f"temp={profile.rag.temperature}, max_tokens={profile.rag.max_tokens}"
    )
    print_fn(
        f"  {ui.dim('Agentic defaults    :')} "
        f"max_steps={profile.agentic.max_steps}, "
        f"max_chars_per_page={profile.agentic.max_chars_per_page}"
    )
    print_fn("")

    # Stage all edits in local variables so cancelling mid-flow leaves profile untouched.
    new_base_url = _prompt_with_default("LLM base URL", profile.llm.base_url, input_fn=input_fn, theme=ui)
    new_model = _prompt_with_default("LLM model", profile.llm.model, input_fn=input_fn, theme=ui)
    new_api_key = _prompt_secret("LLM API key", profile.llm.api_key, secret_fn=secret_fn, theme=ui)

    cert = _prompt_with_default(
        "LLM SSL cert file ('none' to clear)",
        profile.llm.ssl_cert_file or "none",
        input_fn=input_fn,
        theme=ui,
    )
    new_ssl_cert = None if cert.lower() in ("", "none") else cert

    rer_en = _prompt_with_default(
        "Enable reranker? (y/n)",
        "y" if profile.reranker.enabled else "n",
        input_fn=input_fn,
        theme=ui,
    ).lower()
    new_rer_enabled = rer_en in ("y", "yes", "true", "1")
    new_rer_type = profile.reranker.type
    new_rer_model = profile.reranker.model
    if new_rer_enabled:
        new_rer_type = _prompt_with_default(
            "Reranker type (late_interaction / cross_encoder)",
            profile.reranker.type,
            input_fn=input_fn,
            theme=ui,
        )
        new_rer_model = _prompt_with_default(
            "Reranker model", profile.reranker.model, input_fn=input_fn, theme=ui
        )

    new_default_emb = _prompt_with_default(
        "Default embedding model", profile.default_embedding_model, input_fn=input_fn, theme=ui
    )

    hf_dir = _prompt_with_default(
        "HF cache dir ('auto' to clear)",
        profile.hf_cache_dir or "auto",
        input_fn=input_fn,
        theme=ui,
    )
    new_hf_dir = None if hf_dir.lower() in ("", "auto") else str(Path(hf_dir).expanduser().resolve())

    dbs_dir = _prompt_with_default(
        "Default ChromaDBs directory ('none' to clear)",
        profile.default_dbs_dir or "none",
        input_fn=input_fn,
        theme=ui,
    )
    new_dbs_dir = None if dbs_dir.lower() in ("", "none") else str(Path(dbs_dir).expanduser().resolve())

    # Optional advanced RAG / Agentic defaults (staged atomically alongside basic settings)
    new_k_standard = profile.rag.k_standard
    new_k_deep_dive = profile.rag.k_deep_dive
    new_top_n = profile.rag.top_n_after_rerank
    new_bm25 = profile.rag.bm25_enabled
    new_title_boost = profile.rag.title_boost_enabled
    new_hyde = profile.rag.hyde_enabled
    new_temp = profile.rag.temperature
    new_max_tokens = profile.rag.max_tokens
    new_max_steps = profile.agentic.max_steps
    new_max_chars = profile.agentic.max_chars_per_page

    adv = _prompt_with_default(
        "Configure advanced RAG / Agentic defaults? (y/N)",
        "n",
        input_fn=input_fn,
        theme=ui,
    ).lower()
    if adv in ("y", "yes"):
        def _parse_int(raw: str, fallback: int, minimum: int = 1) -> int:
            try:
                val = int(raw)
                return val if val >= minimum else fallback
            except ValueError:
                return fallback

        def _parse_float(raw: str, fallback: float, minimum: float = 0.0) -> float:
            try:
                val = float(raw)
                return val if val >= minimum else fallback
            except ValueError:
                return fallback

        new_k_standard = _parse_int(
            _prompt_with_default("RAG search depth (k_standard)", str(new_k_standard), input_fn=input_fn, theme=ui),
            new_k_standard,
        )
        new_k_deep_dive = _parse_int(
            _prompt_with_default("RAG Deep Dive depth (k_deep_dive)", str(new_k_deep_dive), input_fn=input_fn, theme=ui),
            new_k_deep_dive,
        )
        new_top_n = _parse_int(
            _prompt_with_default("Top-N after rerank", str(new_top_n), input_fn=input_fn, theme=ui),
            new_top_n,
        )
        new_bm25 = _prompt_with_default(
            "Enable BM25 hybrid retrieval? (y/n)", "y" if new_bm25 else "n", input_fn=input_fn, theme=ui
        ).lower() in ("y", "yes", "true", "1")
        new_title_boost = _prompt_with_default(
            "Enable title/identifier boost? (y/n)", "y" if new_title_boost else "n", input_fn=input_fn, theme=ui
        ).lower() in ("y", "yes", "true", "1")
        new_hyde = _prompt_with_default(
            "Enable HyDE? (y/n)", "y" if new_hyde else "n", input_fn=input_fn, theme=ui
        ).lower() in ("y", "yes", "true", "1")
        new_temp = _parse_float(
            _prompt_with_default("LLM temperature", str(new_temp), input_fn=input_fn, theme=ui),
            new_temp,
        )
        new_max_tokens = _parse_int(
            _prompt_with_default("Max answer length (tokens)", str(new_max_tokens), input_fn=input_fn, theme=ui),
            new_max_tokens,
        )
        new_max_steps = _parse_int(
            _prompt_with_default("Agentic max steps", str(new_max_steps), input_fn=input_fn, theme=ui),
            new_max_steps,
        )
        new_max_chars = _parse_int(
            _prompt_with_default("Agentic max chars per page", str(new_max_chars), input_fn=input_fn, theme=ui),
            new_max_chars,
        )

    profile.llm.base_url = new_base_url
    profile.llm.model = new_model
    profile.llm.api_key = new_api_key
    profile.llm.ssl_cert_file = new_ssl_cert
    profile.reranker.enabled = new_rer_enabled
    profile.reranker.type = new_rer_type
    profile.reranker.model = new_rer_model
    profile.default_embedding_model = new_default_emb
    profile.hf_cache_dir = new_hf_dir
    profile.default_dbs_dir = new_dbs_dir
    profile.rag.k_standard = new_k_standard
    profile.rag.k_deep_dive = new_k_deep_dive
    profile.rag.top_n_after_rerank = new_top_n
    profile.rag.bm25_enabled = new_bm25
    profile.rag.title_boost_enabled = new_title_boost
    profile.rag.hyde_enabled = new_hyde
    profile.rag.temperature = new_temp
    profile.rag.max_tokens = new_max_tokens
    profile.agentic.max_steps = new_max_steps
    profile.agentic.max_chars_per_page = new_max_chars

    saved_path = save_fn(profile)
    print_fn(ui.ok(f"Settings saved to {saved_path}"))


def main(
    *,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    print_fn: Callable[[str], None] = print,
    use_color: Optional[bool] = None,
) -> int:
    profile = load_profile()
    ui = Theme(use_color=(False if (use_color is None and print_fn is not print) else use_color))
    first_render = True

    print_fn(ui.banner())

    while True:
        if not first_render:
            print_fn("")
        first_render = False

        print_fn(ui.divider())
        for line in ui.format_status_lines(
            profile, resolve_hf_home(profile), _default_dbs_hint(profile)
        ):
            print_fn(line)
        print_fn(ui.divider())
        print_fn(f"  {ui.key('1')} Chat with documentation (Web / Terminal)")
        print_fn(f"  {ui.key('2')} Extract HTML documentation into a ChromaDB")
        print_fn(f"  {ui.key('3')} Evaluate chatbot with a Q/A dataset")
        print_fn(f"  {ui.key('4')} Download / manage local models (HF_HOME)")
        print_fn(f"  {ui.key('5')} Configure settings (LLM, SSL cert, reranker)")
        print_fn(f"  {ui.key('q')} Quit")
        print_fn(ui.dim("\n  Tip: press Ctrl+C (or type :b / :c) inside any flow to return here."))

        try:
            choice = input_fn("\nSelect [1-5, q]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print_fn("\nBye!")
            return 0

        try:
            if choice == "1":
                flow_chat(
                    profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, theme=ui
                )
            elif choice == "2":
                flow_extract(
                    profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, theme=ui
                )
            elif choice == "3":
                flow_evaluate(
                    profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, theme=ui
                )
            elif choice == "4":
                flow_models(profile, input_fn=input_fn, print_fn=print_fn, theme=ui)
            elif choice == "5":
                flow_settings(
                    profile, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, theme=ui
                )
            elif choice in ("q", "quit", "exit"):
                print_fn("Bye!")
                return 0
            else:
                print_fn(ui.warn("Invalid choice. Please enter 1-5 or q."))
        except (FlowCancelled, KeyboardInterrupt):
            print_fn(f"\n{ui.dim('Cancelled — returning to main menu.')}")
