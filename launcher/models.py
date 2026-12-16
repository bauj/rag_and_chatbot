"""
Fast local-only Hugging Face cache inspection and interactive missing-model prompt.

Anti-goal enforced here: `profile.llm.ssl_cert_file` is NEVER applied to Hugging Face
downloads (an internal LLM CA bundle breaks public TLS to huggingface.co).
"""

import os
from pathlib import Path
import subprocess
import sys
from typing import Callable, List, Optional, Sequence, Tuple

from download_models import _IGNORE_PATTERNS, normalize_repo_id
from .profile import LauncherProfile, is_running_in_container, save_profile
from .ui import BACK_TOKENS, MENU_BACK_TOKENS, Theme

REPO_ROOT = Path(__file__).resolve().parent.parent


def normalize_hf_home_dir(path: Path) -> Path:
    """If the user points directly at `<hf_home>/hub`, normalize to its parent `HF_HOME`."""
    resolved = Path(path).expanduser().resolve()
    if resolved.name == "hub" and any(resolved.glob("models--*")):
        return resolved.parent
    return resolved


def apply_hf_home(hf_home: Path, *, offline: bool = False) -> Path:
    """Apply `hf_home` to env vars AND already-imported `huggingface_hub.constants`.

    `huggingface_hub.constants` evaluates HF_HOME / HF_HUB_CACHE / HF_HUB_OFFLINE
    once at import time, so mutating `os.environ` alone is ignored by downstream
    sentence-transformers/transformers calls in the same process.
    """
    resolved = normalize_hf_home_dir(hf_home)
    hub_dir = resolved / "hub"

    os.environ["HF_HOME"] = str(resolved)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    hfc = sys.modules.get("huggingface_hub.constants")
    if hfc is not None:
        hfc.HF_HOME = str(resolved)
        hfc.HF_HUB_CACHE = str(hub_dir)
        hfc.HUGGINGFACE_HUB_CACHE = str(hub_dir)
        if hasattr(hfc, "HF_ASSETS_CACHE"):
            hfc.HF_ASSETS_CACHE = str(resolved / "assets")
        if hasattr(hfc, "HUGGINGFACE_ASSETS_CACHE"):
            hfc.HUGGINGFACE_ASSETS_CACHE = str(resolved / "assets")
        if hasattr(hfc, "HF_XET_CACHE"):
            hfc.HF_XET_CACHE = str(resolved / "xet")
        if offline and hasattr(hfc, "HF_HUB_OFFLINE"):
            hfc.HF_HUB_OFFLINE = True

    return resolved


def resolve_hf_home(
    profile: LauncherProfile,
    *,
    session_hf_home: Optional[str] = None,
) -> Path:
    """Resolve active HF_HOME using the spec's precedence order:

    1. in-session user choice (`session_hf_home`)
    2. explicit `HF_HOME` environment variable
    3. `profile.hf_cache_dir`
    4. `/data/hf_cache` (inside container) or `~/.cache/huggingface` (native Linux)
    """
    if session_hf_home:
        return normalize_hf_home_dir(Path(session_hf_home))

    env_hf_home = os.environ.get("HF_HOME")
    if env_hf_home:
        return normalize_hf_home_dir(Path(env_hf_home))

    if profile.hf_cache_dir:
        return normalize_hf_home_dir(Path(profile.hf_cache_dir))

    if is_running_in_container():
        return Path("/data/hf_cache")

    return Path.home() / ".cache" / "huggingface"


def is_model_cached(model_id: str, hf_home: Path) -> bool:
    """Check in milliseconds whether `model_id` has a local snapshot in `hf_home`."""
    from huggingface_hub import snapshot_download

    repo_id = normalize_repo_id(model_id)
    hub_dir = normalize_hf_home_dir(hf_home) / "hub"
    if not hub_dir.is_dir():
        return False
    try:
        snapshot_download(
            repo_id=repo_id,
            local_files_only=True,
            cache_dir=str(hub_dir),
            ignore_patterns=_IGNORE_PATTERNS,
        )
        return True
    except Exception:
        return False


def find_missing_models(
    required_models: Sequence[Tuple[str, str]],
    hf_home: Path,
) -> List[Tuple[str, str]]:
    """Return unique (role, repo_id) pairs that are not yet cached under `hf_home`."""
    missing: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for role, model_id in required_models:
        repo_id = normalize_repo_id(model_id)
        if repo_id in seen:
            continue
        seen.add(repo_id)
        if not is_model_cached(repo_id, hf_home):
            missing.append((role, repo_id))
    return missing


def build_hf_download_env(
    hf_home: Path,
    llm_ssl_cert_file: Optional[str] = None,
    base_env: Optional[dict] = None,
) -> dict:
    """Construct subprocess env for `download_models.py`.

    Explicitly strips offline flags and never forwards `llm_ssl_cert_file` into
    `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE`.
    """
    env = dict(base_env if base_env is not None else os.environ)
    resolved = normalize_hf_home_dir(hf_home)
    hub_dir = resolved / "hub"
    env["HF_HOME"] = str(resolved)
    env["HF_HUB_CACHE"] = str(hub_dir)
    env["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    for offline_var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        env.pop(offline_var, None)

    if llm_ssl_cert_file:
        resolved_llm_cert = str(Path(llm_ssl_cert_file).expanduser().resolve())
        for tls_var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
            cur = env.get(tls_var)
            if cur and (cur == llm_ssl_cert_file or str(Path(cur).expanduser().resolve()) == resolved_llm_cert):
                env.pop(tls_var, None)

    return env


def download_models_subprocess(
    models: Sequence[Tuple[str, str]],
    hf_home: Path,
    *,
    profile_name: Optional[str] = None,
    llm_ssl_cert_file: Optional[str] = None,
) -> int:
    """Invoke `download_models.py` as a subprocess to download models into `hf_home`."""
    script = str(REPO_ROOT / "download_models.py")
    env = build_hf_download_env(hf_home, llm_ssl_cert_file=llm_ssl_cert_file)
    Path(hf_home).mkdir(parents=True, exist_ok=True)

    if profile_name:
        cmd = [sys.executable, script, "--profile", profile_name]
        return subprocess.run(cmd, env=env).returncode

    for role, model_id in models:
        flag = "--reranker" if role == "reranker" else "--embedding"
        cmd = [sys.executable, script, flag, normalize_repo_id(model_id)]
        rc = subprocess.run(cmd, env=env).returncode
        if rc != 0:
            return rc
    return 0


def ensure_models_available(
    required_models: Sequence[Tuple[str, str]],
    profile: LauncherProfile,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    session_hf_home: Optional[str] = None,
    save_fn: Callable[[LauncherProfile], Path] = save_profile,
    download_fn: Callable[..., int] = download_models_subprocess,
    find_missing_fn: Callable[[Sequence[Tuple[str, str]], Path], List[Tuple[str, str]]] = find_missing_models,
    theme: Optional[Theme] = None,
) -> Optional[Path]:
    """Ensure all `required_models` are cached locally, prompting if any are missing.

    Returns the resolved `hf_home` Path once all models are available (and sets
    `os.environ["HF_HOME"]`), or `None` if the user cancels.
    """
    ui = theme if theme is not None else Theme(use_color=False if print_fn is not print else None)
    cur_session = session_hf_home
    while True:
        hf_home = resolve_hf_home(profile, session_hf_home=cur_session)
        missing = find_missing_fn(required_models, hf_home)
        if not missing:
            return apply_hf_home(hf_home)

        print_fn(f"\n{ui.warn('Missing local Hugging Face model(s)')} in HF_HOME={hf_home}:")
        for role, repo_id in missing:
            print_fn(f"  - {ui.badge(role, style='warn')} {repo_id}")

        print_fn("\nChoose an option:")
        print_fn(f"  {ui.key('1')} Download missing model(s) now into {hf_home}")
        print_fn(f"  {ui.key('2')} Specify an existing local Hugging Face cache directory (HF_HOME)")
        print_fn(f"  {ui.key('b')} Cancel / return to menu")

        try:
            choice = input_fn("Select [1-2, b]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            return None

        if choice == "1":
            rc = download_fn(
                missing,
                hf_home,
                llm_ssl_cert_file=profile.llm.ssl_cert_file,
            )
            if rc != 0:
                print_fn(ui.err(f"Download failed (exit code {rc})."))
        elif choice == "2":
            try:
                raw_dir = input_fn("Path to existing HF_HOME directory: ").strip()
            except (KeyboardInterrupt, EOFError):
                return None
            if not raw_dir or raw_dir.lower() in BACK_TOKENS:
                continue
            candidate = normalize_hf_home_dir(Path(raw_dir))
            if not candidate.is_dir():
                print_fn(ui.warn(f"Directory does not exist: {candidate}"))
                continue
            cur_session = str(candidate)
            apply_hf_home(candidate)
            profile.hf_cache_dir = str(candidate)
            save_fn(profile)
            print_fn(ui.ok(f"Updated HF_HOME to {candidate}. Re-checking cache..."))
        elif choice in ("3", "q") or choice in MENU_BACK_TOKENS:
            return None
        else:
            print_fn(ui.warn("Invalid choice. Please enter 1, 2, or b."))
