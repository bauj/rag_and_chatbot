"""
Selectively download local models to the HuggingFace cache (~/.cache/huggingface/hub)
without loading weights into RAM (uses huggingface_hub.snapshot_download directly).

Run before using the chatbot or extraction with local models (chatbot runs with
HF_HUB_OFFLINE=1):

    python download_models.py --from-config
    python download_models.py --profile recommended
    python download_models.py --list-profiles
    python download_models.py --embedding ibm-granite/granite-embedding-97m-multilingual-r2
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATHS = (
    REPO_ROOT / "extraction" / "config.json",
    REPO_ROOT / "chatbot" / "config.json",
)

# Skip non-PyTorch weight formats (TF/Flax/Rust/ONNX/OpenVINO) that sentence-transformers never loads.
_IGNORE_PATTERNS = ["*.h5", "*.msgpack", "*.ot", "onnx/*", "openvino/*"]

PROFILES: Dict[str, dict] = {
    "recommended": {
        "description": "Multilingual 32K-ctx embedder + fast English ColBERT reranker (~520 MB)",
        "embedding": "ibm-granite/granite-embedding-97m-multilingual-r2",
        "reranker": "answerdotai/answerai-colbert-small-v1",
        "reranker_type": "late_interaction",
    },
    "english-fast": {
        "description": "Fastest CPU indexing & query on English corpora (~220 MB)",
        "embedding": "sentence-transformers/all-MiniLM-L6-v2",
        "reranker": "answerdotai/answerai-colbert-small-v1",
        "reranker_type": "late_interaction",
    },
    "multilingual": {
        "description": "Full multilingual embedder + 7-language EU ColBERT reranker (~990 MB; slow on CPU)",
        "embedding": "ibm-granite/granite-embedding-97m-multilingual-r2",
        "reranker": "VAGOsolutions/SauerkrautLM-Multi-ModernColBERT",
        "reranker_type": "late_interaction",
    },
    "cross-encoder": {
        "description": "Legacy MiniLM + BAAI/bge-reranker-v2-m3 cross-encoder (~2.3 GB)",
        "embedding": "sentence-transformers/all-MiniLM-L6-v2",
        "reranker": "BAAI/bge-reranker-v2-m3",
        "reranker_type": "cross_encoder",
    },
}


def normalize_repo_id(model_id: str) -> str:
    """Expand shorthand sentence-transformers IDs (e.g. 'all-MiniLM-L6-v2') to full HF repo IDs."""
    cleaned = model_id.strip()
    if "/" not in cleaned:
        return f"sentence-transformers/{cleaned}"
    return cleaned


def _collect_from_configs(config_paths: Sequence[Path]) -> List[Tuple[str, str]]:
    """Extract unique local (role, repo_id) entries from extraction/chatbot JSON configs."""
    seen: set = set()
    targets: List[Tuple[str, str]] = []

    def _add(role: str, model_id: str) -> None:
        repo_id = normalize_repo_id(model_id)
        if repo_id not in seen:
            seen.add(repo_id)
            targets.append((role, repo_id))

    for path in config_paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        emb = data.get("embedding")
        if isinstance(emb, dict):
            emb_type = emb.get("type", "local")
            emb_model = emb.get("model")
            if emb_type == "local" and emb_model:
                _add("embedding", emb_model)

        rer = data.get("reranker")
        if isinstance(rer, dict):
            rer_model = rer.get("model")
            if rer_model:
                _add("reranker", rer_model)

    return targets


def _download_one(role: str, model_id: str) -> None:
    """Download a model repository to the local HuggingFace cache without loading weights into RAM."""
    from huggingface_hub import snapshot_download

    repo_id = normalize_repo_id(model_id)
    print(f"Downloading {role} ({repo_id})...")
    snapshot_download(repo_id=repo_id, ignore_patterns=_IGNORE_PATTERNS)
    print("  Done.")


def _print_profiles() -> None:
    print("Available model profiles:\n")
    for name, info in PROFILES.items():
        print(f"  {name}")
        print(f"    {info['description']}")
        print(f"    embedding : {info['embedding']}")
        print(f"    reranker  : {info['reranker']} ({info['reranker_type']})\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Selectively download local embedding/reranker models to the HuggingFace cache."
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="List named model profiles with size/speed guidance and exit.",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default=None,
        help="Named preset to download (default: 'recommended' when no other flag is given).",
    )
    parser.add_argument(
        "--from-config",
        nargs="*",
        metavar="CONFIG_JSON",
        default=None,
        help=(
            "Read local models from config JSON file(s). With no paths, reads "
            "extraction/config.json and chatbot/config.json if present."
        ),
    )
    parser.add_argument(
        "--embedding",
        default=None,
        help="Download a specific local embedding model ID.",
    )
    parser.add_argument(
        "--reranker",
        default=None,
        help="Download a specific local reranker model ID.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print which models would be downloaded without downloading anything.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_profiles:
        _print_profiles()
        return 0

    targets: List[Tuple[str, str]] = []

    if args.from_config is not None:
        if len(args.from_config) == 0:
            paths = [p for p in DEFAULT_CONFIG_PATHS if p.exists()]
            if not paths:
                print(
                    "Error: no config files found at extraction/config.json or chatbot/config.json.\n"
                    "Pass explicit paths (--from-config path/to/config.json) or use --profile.",
                    file=sys.stderr,
                )
                return 1
        else:
            paths = [Path(p) for p in args.from_config]
            missing = [str(p) for p in paths if not p.exists()]
            if missing:
                print(f"Error: config file(s) not found: {', '.join(missing)}", file=sys.stderr)
                return 1
        targets.extend(_collect_from_configs(paths))
    elif args.embedding or args.reranker:
        if args.embedding:
            targets.append(("embedding", normalize_repo_id(args.embedding)))
        if args.reranker:
            targets.append(("reranker", normalize_repo_id(args.reranker)))
    else:
        profile_name = args.profile or "recommended"
        prof = PROFILES[profile_name]
        targets.append(("embedding", prof["embedding"]))
        targets.append(("reranker", prof["reranker"]))

    if not targets:
        print("No local models to download (API embedding / reranker disabled).")
        return 0

    if args.dry_run:
        print("Dry run — models that would be downloaded:")
        for role, repo_id in targets:
            print(f"  - [{role}] {repo_id}")
        return 0

    for role, repo_id in targets:
        _download_one(role, repo_id)

    print(f"\nDownloaded {len(targets)} model(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
