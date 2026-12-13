"""
ChromaDB discovery and lightweight metadata inspection (no PyTorch import).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class CorpusInfo:
    """Metadata discovered from an on-disk ChromaDB directory."""

    name: str
    chromadb_path: Path
    collection_name: str
    embedding_model: Optional[str]
    chunk_count: int


def _is_chromadb_dir(path: Path) -> bool:
    return path.is_dir() and (path / "chroma.sqlite3").is_file()


def discover_chromadbs(raw_input: str) -> List[Path]:
    """Discover ChromaDB directories from a single path, comma-separated list, or parent folder.

    Parent folders are scanned up to depth 2 for directories containing `chroma.sqlite3`.
    """
    found: List[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        resolved = p.resolve()
        if resolved not in seen:
            seen.add(resolved)
            found.append(resolved)

    parts = [part.strip() for part in raw_input.split(",") if part.strip()]
    for part in parts:
        root = Path(part).expanduser()
        if _is_chromadb_dir(root):
            _add(root)
            continue
        if not root.is_dir():
            continue

        # Depth 1
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if _is_chromadb_dir(child):
                _add(child)
                continue
            # Depth 2
            for grandchild in sorted(child.iterdir()):
                if _is_chromadb_dir(grandchild):
                    _add(grandchild)

    return found


def derive_display_name(chromadb_path: Path) -> str:
    """Derive a human-friendly corpus name from a ChromaDB directory path."""
    resolved = chromadb_path.resolve()
    if resolved.name.lower() == "chromadb" and resolved.parent.name:
        return resolved.parent.name
    return resolved.name


def inspect_chromadb(path: Path) -> CorpusInfo:
    """Read collection name, embedding_model metadata, and chunk count without loading PyTorch."""
    import chromadb
    from chromadb.api.shared_system_client import SharedSystemClient

    resolved = Path(path).expanduser().resolve()
    client = chromadb.PersistentClient(path=str(resolved))
    try:
        collections = client.list_collections()

        if not collections:
            return CorpusInfo(
                name=derive_display_name(resolved),
                chromadb_path=resolved,
                collection_name="documentation",
                embedding_model=None,
                chunk_count=0,
            )

        col = collections[0]
        col_name = col.name if hasattr(col, "name") else str(col)
        if not hasattr(col, "metadata") or not hasattr(col, "count"):
            col = client.get_collection(col_name)

        metadata = col.metadata or {}
        embedding_model = metadata.get("embedding_model")
        try:
            chunk_count = int(col.count())
        except Exception:
            chunk_count = 0

        return CorpusInfo(
            name=derive_display_name(resolved),
            chromadb_path=resolved,
            collection_name=col_name,
            embedding_model=embedding_model,
            chunk_count=chunk_count,
        )
    finally:
        # Release Chroma's process-global SharedSystemClient entry so a subsequent
        # langchain_chroma.Chroma(...) call in the same process never collides on
        # Settings differences.
        try:
            if hasattr(client, "_system") and hasattr(client._system, "stop"):
                client._system.stop()
        except Exception:
            pass
        SharedSystemClient.clear_system_cache()


def discover_and_inspect(raw_input: str) -> List[CorpusInfo]:
    """Discover all ChromaDBs from `raw_input`, inspect them, and disambiguate duplicate names."""
    paths = discover_chromadbs(raw_input)
    infos = [inspect_chromadb(p) for p in paths]

    counts: Dict[str, int] = {}
    for info in infos:
        counts[info.name] = counts.get(info.name, 0) + 1

    seen_names: Dict[str, int] = {}
    for info in infos:
        if counts[info.name] > 1:
            idx = seen_names.get(info.name, 0) + 1
            seen_names[info.name] = idx
            if idx > 1:
                info.name = f"{info.name}_{idx}"

    return infos
