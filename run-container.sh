#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

IMAGE_NAME="${RAG_IMAGE_NAME:-rag-and-chatbot:latest}"
DATA_DIR="${SCRIPT_DIR}/data"
DOCS_SPECS=()
DBS_SPECS=()
HF_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
CERT_FILE=""
PORT="${GRADIO_SERVER_PORT:-7860}"
FORCE_BUILD=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Build (if needed) and run the rag_and_chatbot interactive launcher in Podman or Docker.

Options:
  --build                   Rebuild the container image before running
  --data <dir>              Host data directory mounted at /data (default: ./data)
  --docs <[name=]dir>       Host HTML docs directory (repeatable).
                            Single path mounts at /data/docs (default: <data>/docs).
                            Multiple paths or name=dir mount at /data/docs/<name>.
  --dbs <[name=]dir>        Host ChromaDBs directory (repeatable).
                            Single path mounts at /data/dbs (default: <data>/dbs).
                            Multiple paths or name=dir mount at /data/dbs/<name>.
  --hf-cache <dir>          Host Hugging Face cache mounted at /data/hf_cache
                            (default: \$HF_HOME or ~/.cache/huggingface)
  --cert <file>             Optional CA bundle file for LLM/judge TLS (never used for HF downloads)
  --port <port>             Gradio Web UI port (default: 7860)
  --image <name>            Container image tag (default: rag-and-chatbot:latest)
  -h, --help                Show this help message

Environment variables:
  CONTAINER_ENGINE    Force 'podman' or 'docker' (auto-detected by default)
  SELINUX_RELABEL     Set '1' to relabel mounts with :Z instead of using --security-opt label=disable
  LLM_BASE_URL        Forwarded to container if set
  LLM_API_KEY         Forwarded to container if set
  LLM_MODEL           Forwarded to container if set
EOF
}

abs_dir() {
  mkdir -p "$1"
  (cd "$1" && pwd)
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build) FORCE_BUILD=1; shift ;;
    --data) DATA_DIR="$2"; shift 2 ;;
    --docs) DOCS_SPECS+=("$2"); shift 2 ;;
    --dbs) DBS_SPECS+=("$2"); shift 2 ;;
    --hf-cache) HF_CACHE_DIR="$2"; shift 2 ;;
    --cert) CERT_FILE="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --image) IMAGE_NAME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

# Auto-detect container engine
if [[ -n "${CONTAINER_ENGINE:-}" ]]; then
  ENGINE="$CONTAINER_ENGINE"
elif command -v podman >/dev/null 2>&1; then
  ENGINE="podman"
elif command -v docker >/dev/null 2>&1; then
  ENGINE="docker"
else
  echo "Error: neither 'podman' nor 'docker' was found in PATH." >&2
  exit 1
fi

# Handle SELinux enforcing mode:
# Default to `--security-opt label=disable` rather than `:Z` so we never
# recursively relabel shared host directories (e.g. HF_HOME / docs) or fail on
# subdirectories owned by other users. Set SELINUX_RELABEL=1 to opt into `:Z`.
Z_OPT=""
SECURITY_ARGS=()
if [[ "${SELINUX_RELABEL:-}" == "1" ]]; then
  Z_OPT=":Z"
elif [[ "${SELINUX_RELABEL:-}" != "0" ]] && command -v getenforce >/dev/null 2>&1; then
  if [[ "$(getenforce 2>/dev/null || true)" == "Enforcing" ]]; then
    SECURITY_ARGS+=(--security-opt label=disable)
  fi
fi

# Ensure core host mount directories exist before starting container
DATA_DIR="$(abs_dir "$DATA_DIR")"
HF_CACHE_DIR="$(abs_dir "$HF_CACHE_DIR")"

# Build image if missing or --build requested
if [[ "$FORCE_BUILD" -eq 1 ]] || ! "$ENGINE" image exists "$IMAGE_NAME" 2>/dev/null; then
  # `docker image exists` is Podman-only; fall back to `docker image inspect`
  if [[ "$FORCE_BUILD" -eq 1 ]] || ! "$ENGINE" image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    echo "Building container image '${IMAGE_NAME}' with ${ENGINE}..."
    "$ENGINE" build -t "$IMAGE_NAME" "$SCRIPT_DIR"
  fi
fi

RUN_ARGS=(
  run --rm -it
  --network=host
  ${SECURITY_ARGS[@]+"${SECURITY_ARGS[@]}"}
  -e "GRADIO_SERVER_PORT=${PORT}"
  -v "${DATA_DIR}:/data${Z_OPT}"
  -v "${HF_CACHE_DIR}:/data/hf_cache${Z_OPT}"
)

append_multi_mounts() {
  local flag="$1"
  local container_root="$2"
  local default_dir="$3"
  shift 3
  local specs=("$@")

  if [[ ${#specs[@]} -eq 0 ]]; then
    local host_abs
    host_abs="$(abs_dir "$default_dir")"
    RUN_ARGS+=(-v "${host_abs}:${container_root}${Z_OPT}")
    return
  fi

  if [[ ${#specs[@]} -eq 1 && "${specs[0]}" != *=* ]]; then
    local host_abs
    host_abs="$(abs_dir "${specs[0]}")"
    RUN_ARGS+=(-v "${host_abs}:${container_root}${Z_OPT}")
    return
  fi

  mkdir -p "$default_dir"
  local -A seen_names=()
  local spec name raw_dir host_abs
  for spec in "${specs[@]}"; do
    if [[ "$spec" == *=* ]]; then
      name="${spec%%=*}"
      raw_dir="${spec#*=}"
    else
      raw_dir="$spec"
      host_abs="$(abs_dir "$raw_dir")"
      name="$(basename "$host_abs")"
    fi

    if [[ -z "$name" || "$name" == "." || "$name" == ".." || "$name" == */* ]]; then
      echo "Error: invalid mount name '${name}' for ${flag} ('${spec}')." >&2
      exit 1
    fi
    if [[ -z "$raw_dir" ]]; then
      echo "Error: missing directory path for ${flag} ('${spec}')." >&2
      exit 1
    fi
    if [[ -n "${seen_names[$name]:-}" ]]; then
      echo "Error: duplicate mount name '${name}' for ${flag}. Use '${flag} <name>=<dir>' to disambiguate." >&2
      exit 1
    fi
    seen_names[$name]=1

    host_abs="$(abs_dir "$raw_dir")"
    RUN_ARGS+=(-v "${host_abs}:${container_root}/${name}${Z_OPT}")
  done
}

append_multi_mounts "--docs" "/data/docs" "${DATA_DIR}/docs" ${DOCS_SPECS[@]+"${DOCS_SPECS[@]}"}
append_multi_mounts "--dbs" "/data/dbs" "${DATA_DIR}/dbs" ${DBS_SPECS[@]+"${DBS_SPECS[@]}"}

if [[ -n "$CERT_FILE" ]]; then
  if [[ ! -f "$CERT_FILE" ]]; then
    echo "Error: SSL certificate file not found: $CERT_FILE" >&2
    exit 1
  fi
  CERT_ABS="$(cd "$(dirname "$CERT_FILE")" && pwd)/$(basename "$CERT_FILE")"
  RO_OPT=":ro"
  [[ -n "$Z_OPT" ]] && RO_OPT=":ro,Z"
  RUN_ARGS+=(
    -v "${CERT_ABS}:/data/certs/llm.crt${RO_OPT}"
    -e "LLM_SSL_CERT_FILE=/data/certs/llm.crt"
  )
fi

for var in LLM_BASE_URL LLM_API_KEY LLM_MODEL; do
  if [[ -n "${!var:-}" ]]; then
    RUN_ARGS+=(-e "${var}=${!var}")
  fi
done

exec "$ENGINE" "${RUN_ARGS[@]}" "$IMAGE_NAME"
