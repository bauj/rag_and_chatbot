"""
Multi-corpus registry with lazy loading and shared embedding/reranker caches.

Allows the Web UI to switch between multiple self-contained ChromaDB corpora
one at a time without duplicating heavy embedding or reranker weights in RAM.
"""

from dataclasses import dataclass
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .agentic_chatbot import AgenticChatbot
from .config import ChatbotConfig
from .rag_chatbot import DocumentationChatbot, _canonical_model_name


@dataclass(frozen=True)
class CorpusSpec:
    """Descriptor for a single selectable documentation corpus."""

    name: str
    chromadb_path: str
    config: ChatbotConfig


class CorpusManager:
    """Lazy-loading registry of (DocumentationChatbot, AgenticChatbot) pairs.

    Corpora sharing the same local embedding model or reranker reuse the
    already-loaded model instances instead of loading duplicate weights.
    """

    def __init__(
        self,
        specs: Sequence[CorpusSpec],
        *,
        chatbot_cls: Callable[..., Any] = DocumentationChatbot,
        agentic_cls: Callable[..., Any] = AgenticChatbot,
        preload_first: bool = True,
    ):
        if not specs:
            raise ValueError("CorpusManager requires at least one CorpusSpec")

        self._specs: Dict[str, CorpusSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"Duplicate corpus name: {spec.name!r}")
            self._specs[spec.name] = spec

        self._chatbot_cls = chatbot_cls
        self._agentic_cls = agentic_cls
        self._loaded: Dict[str, Tuple[Any, Optional[Any]]] = {}
        self._embeddings_cache: Dict[str, Any] = {}
        self._reranker_cache: Dict[Tuple[str, str], Any] = {}
        self._lock = threading.Lock()

        if preload_first:
            self.get(self.default_corpus)

    @property
    def corpus_names(self) -> List[str]:
        return list(self._specs.keys())

    @property
    def default_corpus(self) -> str:
        return next(iter(self._specs.keys()))

    def get_spec(self, name: str) -> CorpusSpec:
        if name not in self._specs:
            raise KeyError(f"Unknown corpus: {name!r}")
        return self._specs[name]

    def is_loaded(self, name: str) -> bool:
        return name in self._loaded

    @staticmethod
    def _embedding_cache_key(cfg: ChatbotConfig) -> Optional[str]:
        if cfg.embedding.type != "local":
            return None
        return _canonical_model_name(cfg.embedding.model)

    @staticmethod
    def _reranker_cache_key(cfg: ChatbotConfig) -> Optional[Tuple[str, str]]:
        if cfg.reranker is None:
            return None
        return (cfg.reranker.type, _canonical_model_name(cfg.reranker.model))

    def get(self, name: str) -> Tuple[Any, Optional[Any]]:
        """Return (DocumentationChatbot, Optional[AgenticChatbot]) for `name`.

        Thread-safe: concurrent requests for the same unloaded corpus only
        instantiate it once.
        """
        if name not in self._specs:
            raise KeyError(f"Unknown corpus: {name!r}")

        loaded = self._loaded.get(name)
        if loaded is not None:
            return loaded

        with self._lock:
            loaded = self._loaded.get(name)
            if loaded is not None:
                return loaded

            spec = self._specs[name]
            cfg = spec.config

            emb_key = self._embedding_cache_key(cfg)
            rer_key = self._reranker_cache_key(cfg)
            preloaded_embeddings = self._embeddings_cache.get(emb_key) if emb_key else None
            preloaded_reranker = self._reranker_cache.get(rer_key) if rer_key else None

            chatbot = self._chatbot_cls(
                cfg,
                preloaded_embeddings=preloaded_embeddings,
                preloaded_reranker=preloaded_reranker,
            )

            if emb_key and emb_key not in self._embeddings_cache:
                loaded_emb = getattr(chatbot, "embeddings", None)
                if loaded_emb is not None:
                    self._embeddings_cache[emb_key] = loaded_emb

            if rer_key and rer_key not in self._reranker_cache:
                loaded_rer = getattr(chatbot, "reranker", None)
                if loaded_rer is not None:
                    self._reranker_cache[rer_key] = loaded_rer

            agentic = None
            if cfg.agentic is not None:
                reranker_score_fn = (
                    chatbot.score_against_query
                    if getattr(chatbot, "reranker", None) is not None
                    else None
                )
                agentic = self._agentic_cls(
                    cfg,
                    vectorstore=chatbot.vectorstore,
                    bm25_index=chatbot.bm25_index,
                    reranker_score_fn=reranker_score_fn,
                    section_select_fn=chatbot.expand_sections,
                    corpus_rows=getattr(chatbot, "corpus_rows", None),
                )

            pair = (chatbot, agentic)
            self._loaded[name] = pair
            return pair
