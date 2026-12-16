"""
User profile persistence, env-var overrides, and secret masking for launch.py.
"""

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Dict, Optional

DEFAULT_EMBEDDING_MODEL = "ibm-granite/granite-embedding-97m-multilingual-r2"
DEFAULT_RERANKER_MODEL = "answerdotai/answerai-colbert-small-v1"


@dataclass
class LLMSettings:
    base_url: str = "http://localhost:11434/v1"
    api_key: str = ""
    model: str = "gemma4:31b"
    ssl_cert_file: Optional[str] = None


@dataclass
class RerankerSettings:
    enabled: bool = True
    type: str = "late_interaction"
    model: str = DEFAULT_RERANKER_MODEL


@dataclass
class RagSettings:
    k_standard: int = 40
    k_deep_dive: int = 60
    top_n_after_rerank: int = 15
    bm25_enabled: bool = True
    title_boost_enabled: bool = True
    hyde_enabled: bool = False
    temperature: float = 0.0
    max_tokens: int = 2000
    expansion_char_budget: int = 60000


@dataclass
class AgenticSettings:
    max_steps: int = 20
    max_chars_per_page: int = 8000
    section_top_n: int = 5
    section_char_budget: int = 15000


@dataclass
class LauncherProfile:
    llm: LLMSettings = field(default_factory=LLMSettings)
    judge_llm: Optional[LLMSettings] = None
    hf_cache_dir: Optional[str] = None
    default_embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker: RerankerSettings = field(default_factory=RerankerSettings)
    rag: RagSettings = field(default_factory=RagSettings)
    agentic: AgenticSettings = field(default_factory=AgenticSettings)
    default_dbs_dir: Optional[str] = None
    docs_dirs: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "LauncherProfile":
        llm_data = data.get("llm") or {}
        llm = LLMSettings(
            base_url=llm_data.get("base_url", "http://localhost:11434/v1"),
            api_key=llm_data.get("api_key", ""),
            model=llm_data.get("model", "gemma4:31b"),
            ssl_cert_file=llm_data.get("ssl_cert_file"),
        )

        judge_data = data.get("judge_llm")
        judge_llm = None
        if isinstance(judge_data, dict):
            judge_llm = LLMSettings(
                base_url=judge_data.get("base_url", llm.base_url),
                api_key=judge_data.get("api_key", ""),
                model=judge_data.get("model", llm.model),
                ssl_cert_file=judge_data.get("ssl_cert_file"),
            )

        rer_data = data.get("reranker") or {}
        reranker = RerankerSettings(
            enabled=bool(rer_data.get("enabled", True)),
            type=rer_data.get("type", "late_interaction"),
            model=rer_data.get("model", DEFAULT_RERANKER_MODEL),
        )

        rag_data = data.get("rag") or {}
        rag = RagSettings(
            k_standard=int(rag_data.get("k_standard", 40)),
            k_deep_dive=int(rag_data.get("k_deep_dive", 60)),
            top_n_after_rerank=int(rag_data.get("top_n_after_rerank", 15)),
            bm25_enabled=bool(rag_data.get("bm25_enabled", True)),
            title_boost_enabled=bool(rag_data.get("title_boost_enabled", True)),
            hyde_enabled=bool(rag_data.get("hyde_enabled", False)),
            temperature=float(rag_data.get("temperature", 0.0)),
            max_tokens=int(rag_data.get("max_tokens", 2000)),
            expansion_char_budget=int(rag_data.get("expansion_char_budget", 60000)),
        )

        ag_data = data.get("agentic") or {}
        agentic = AgenticSettings(
            max_steps=int(ag_data.get("max_steps", 20)),
            max_chars_per_page=int(ag_data.get("max_chars_per_page", 8000)),
            section_top_n=int(ag_data.get("section_top_n", 5)),
            section_char_budget=int(ag_data.get("section_char_budget", 15000)),
        )

        raw_docs_dirs = data.get("docs_dirs")
        docs_dirs = (
            {str(k): str(v) for k, v in raw_docs_dirs.items() if v}
            if isinstance(raw_docs_dirs, dict)
            else {}
        )

        return cls(
            llm=llm,
            judge_llm=judge_llm,
            hf_cache_dir=data.get("hf_cache_dir"),
            default_embedding_model=data.get("default_embedding_model", DEFAULT_EMBEDDING_MODEL),
            reranker=reranker,
            rag=rag,
            agentic=agentic,
            default_dbs_dir=data.get("default_dbs_dir"),
            docs_dirs=docs_dirs,
        )


def is_running_in_container() -> bool:
    """Return True when running inside a Docker or Podman container."""
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def default_profile_path() -> Path:
    """Resolve the persistent profile file path.

    Priority:
    1. $RAG_LAUNCHER_PROFILE
    2. /data/profile.json inside a container when /data is writable
    3. ~/.config/rag_and_chatbot/profile.json
    """
    env_path = os.environ.get("RAG_LAUNCHER_PROFILE")
    if env_path:
        return Path(env_path).expanduser()

    if is_running_in_container():
        data_dir = Path("/data")
        if data_dir.is_dir() and os.access(data_dir, os.W_OK):
            return data_dir / "profile.json"

    return Path.home() / ".config" / "rag_and_chatbot" / "profile.json"


def load_profile(path: Optional[Path] = None) -> LauncherProfile:
    """Load LauncherProfile from disk, or return defaults if not created yet."""
    target = Path(path) if path is not None else default_profile_path()
    if not target.exists():
        return LauncherProfile()
    with open(target, "r", encoding="utf-8") as f:
        data = json.load(f)
    return LauncherProfile.from_dict(data)


def save_profile(profile: LauncherProfile, path: Optional[Path] = None) -> Path:
    """Persist LauncherProfile to disk with owner-only (0600) permissions."""
    target = Path(path) if path is not None else default_profile_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(profile.to_dict(), f, indent=2)
        f.write("\n")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def effective_llm(profile: LauncherProfile) -> LLMSettings:
    """Return runtime LLM settings with env-var overrides applied without mutating profile."""
    return LLMSettings(
        base_url=os.environ.get("LLM_BASE_URL") or profile.llm.base_url,
        api_key=os.environ.get("LLM_API_KEY") if "LLM_API_KEY" in os.environ else profile.llm.api_key,
        model=os.environ.get("LLM_MODEL") or profile.llm.model,
        ssl_cert_file=(
            os.environ.get("LLM_SSL_CERT_FILE")
            if "LLM_SSL_CERT_FILE" in os.environ
            else profile.llm.ssl_cert_file
        ),
    )


def mask_secret(secret: Optional[str]) -> str:
    """Mask an API key for display in menus and prompts."""
    if not secret:
        return "(not set)"
    if len(secret) <= 4:
        return "***"
    return f"***...{secret[-4:]}"
