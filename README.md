# Documentation RAG Chatbot

A chatbot for any project with HTML documentation (Sphinx, Doxygen). Point it at your docs, configure a few JSON fields, and get an intelligent chatbot with multi-module support, dual retrieval modes, and dual interfaces (terminal + web).

## Overview

**Workflow:**
1. **Extract** — parse your HTML docs into a self-contained ChromaDB store (used by both RAG and Agentic modes)
2. **Chat** — query one or multiple corpora through a terminal or Gradio web interface, in RAG or Agentic mode

**Key Features:**
- Works with any HTML documentation (Sphinx, Doxygen, MadCap Flare, or custom)
- Multi-corpus & multi-module support — switch between multiple ChromaDB corpora in the Gradio UI (sharing cached embedding/reranker models in RAM) and filter by module/doc type
- Optional local HTML docs serving (`/local-docs/<corpus>/`) for clickable source links, with collapsible source excerpts when serving from ChromaDB alone, plus LaTeX math rendering
- Two chatbot modes: **RAG** (vector retrieval + reranking) and **Agentic** (deepagents harness, multi-hop page browsing)
- Token-aware chunking (prevents embedding truncation)
- Reranking for better result ranking — late-interaction/ColBERT-style (`answerdotai/answerai-colbert-small-v1`, default, lower latency) or cross-encoder (`BAAI/bge-reranker-v2-m3`)
- BM25 keyword hybrid retrieval (on by default, fused with vector search via Reciprocal Rank Fusion), with a title-only channel for entity lookups
- Optional HyDE retrieval (opt-in — an LLM-written hypothetical passage steers the vector search instead of the raw question)
- Quality scoring (filters low-value content)
- Code block extraction (enables code-aware retrieval, preserved as Markdown)
- Per-symbol Doxygen chunking (one chunk per documented class/method, not just per section)
- Unified interactive launcher (`launch.py`) + container packaging (Podman / Docker on Linux & Windows)
- Configurable LLM and embedding endpoints (local or remote)

## Architecture

```
rag_and_chatbot/
├── launch.py                # Unified interactive CLI launcher (Chat, Extract, Evaluate, Models, Settings)
├── launcher/                # Launcher internals (profile, corpus discovery, HF cache, runner, CLI)
├── download_models.py       # Selective Hugging Face model downloader (--from-config / --profile)
├── Dockerfile               # Corpus-agnostic Linux CPU container image (ENTRYPOINT: launch.py)
├── run-container.sh         # Linux / WSL2 Podman & Docker wrapper
├── run-container.ps1        # Windows PowerShell Podman & Docker wrapper
│
├── extraction/              # Documentation processing pipeline
│   ├── process_docs.py      # Main extractor (ChromaDB)
│   ├── html_parser.py       # Shared HTML parsing utilities
│   ├── config.example.json
│   └── README.md
│
├── chatbot/                 # Chatbot (RAG and Agentic modes)
│   ├── core/
│   │   ├── config.py        # Configuration (ChatbotConfig, AgenticConfig, ...)
│   │   ├── corpus_loader.py # Paginated ChromaDB row loader & page/section reconstruction
│   │   ├── corpus_manager.py# Lazy multi-corpus manager with shared embedding & reranker caches
│   │   ├── rag_chatbot.py   # RAG mode (DocumentationChatbot) — BM25 + HyDE live here too
│   │   ├── bm25_index.py    # BM25 keyword index + Reciprocal Rank Fusion
│   │   └── agentic_chatbot.py       # Agentic mode (AgenticChatbot) — deepagents harness
│   ├── ui/
│   │   ├── terminal.py      # CLI interface
│   │   └── web.py           # Multi-corpus Gradio web UI + local HTML docs serving
│   ├── chatbot.py           # Direct CLI/web entry point
│   └── config.example.json
│
├── evaluator/               # Benchmark & evaluation suite
│   ├── base/                # Base evaluator module
│   │   ├── evaluator.py     # Core evaluation metrics
│   │   ├── config.json      # Evaluator configuration
│   │   ├── dataset.json     # Test questions with tags
│   │   └── README.md
│   │
│   └── benchmark/           # Benchmark orchestration
│       ├── run_benchmark.py # CLI entry point for benchmarks
│       ├── benchmark.py     # Benchmark execution engine
│       ├── analyze_results.py # Results analysis & graphing
│       ├── benchmark_config.json # Hyperparameter configurations
│       └── README.md
│
├── tests/                   # Unit tests
├── requirements.txt
└── README.md
```

## Quick Start

You can run the stack either **locally with Python** (no Docker/Podman needed) or **in a container** (Podman/Docker). Both launch the same interactive menu (`launch.py`) covering Chat, Extraction, Evaluation, local model downloads, and persistent settings.

### Option A — Local Python (Recommended without Docker/Podman)

```bash
git clone <repository-url>
cd rag_and_chatbot

python3 -m venv venv
source venv/bin/activate            # Linux / macOS
# Windows (PowerShell): .\venv\Scripts\Activate.ps1
# Windows (CMD):        venv\Scripts\activate.bat

pip install -r requirements.txt
python launch.py
```

Inside `launch.py`, configure your LLM endpoint once under **Settings** (saved to `~/.config/rag_and_chatbot/profile.json`), download local models under **Models** (or point `HF_HOME` to an existing cache), extract HTML docs, and launch the multi-corpus Gradio Web UI or Terminal UI.

### Option B — Containerized (Podman or Docker)

The container image is corpus-agnostic (`python:3.11-slim` + CPU-only PyTorch; no corpora, configs, or weights baked in). Settings persist on the host in `<data>/profile.json`.

> **No Docker or Podman installed?** Both wrapper scripts exit with an error if neither `podman` nor `docker` is found in `PATH` — use **Option A (`python launch.py`)** above instead.

**Linux / WSL2 ([run-container.sh](run-container.sh)):**
```bash
# Minimal (builds image on first run, uses ./data and ~/.cache/huggingface)
./run-container.sh

# Pointing at existing host ChromaDBs, HTML docs, and HF cache
# Both --dbs and --docs are repeatable and support optional name=dir aliases:
./run-container.sh \
  --dbs project_a=/path/to/project_a_extracted \
  --dbs project_b=/path/to/project_b_extracted \
  --docs project_a=/path/to/project_a_html \
  --hf-cache /path/to/hf_cache \
  --port 7860
```

**Windows PowerShell ([run-container.ps1](run-container.ps1)):**
```powershell
# Minimal (builds image on first run, uses .\data and ~\.cache\huggingface)
.\run-container.ps1

# Multiple corpora / docs (comma-separated, optional name=dir aliases)
.\run-container.ps1 `
  -Dbs project_a=C:\dbs\project_a, project_b=C:\dbs\project_b `
  -Docs project_a=C:\docs\project_a `
  -HfCache C:\hf_cache `
  -Port 7860
```

**Wrapper options:**

| Linux (`run-container.sh`) | Windows (`run-container.ps1`) | Description |
|---|---|---|
| `--dbs <[name=]dir>` | `-Dbs <[name=]dir,...>` | Host ChromaDB directory (repeatable on Linux, comma-separated on Windows). A single path mounts at `/data/dbs` (default: `<data>/dbs`); multiple paths or `name=dir` mount at `/data/dbs/<name>`. |
| `--docs <[name=]dir>` | `-Docs <[name=]dir,...>` | Host HTML documentation directory (repeatable / comma-separated). A single path mounts at `/data/docs` (default: `<data>/docs`); multiple paths or `name=dir` mount at `/data/docs/<name>`. |
| `--hf-cache <dir>` | `-HfCache <dir>` | Host Hugging Face model cache mounted at `/data/hf_cache` (default: `$HF_HOME` or `~/.cache/huggingface`). |
| `--data <dir>` | `-Data <dir>` | Host data directory mounted at `/data`, where `profile.json` and default outputs are stored (default: `./data`). |
| `--port <port>` | `-Port <port>` | Gradio Web UI port (default: `7860`, or `$GRADIO_SERVER_PORT`). |
| `--cert <file>` | `-Cert <file>` | Optional custom CA bundle file for LLM/judge TLS (mounted read-only; never applied to Hugging Face downloads). |
| `--build` | `-Build` | Force rebuilding the container image before running (otherwise built automatically if missing). |
| `--image <name>` | `-Image <name>` | Container image tag (default: `rag-and-chatbot:latest`, or `$RAG_IMAGE_NAME`). |
| `-h`, `--help` | `-Help` | Show usage help. |

**Environment variables & platform notes:**
- `CONTAINER_ENGINE=podman|docker` — override engine auto-detection.
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` — forwarded into the container if set (override saved profile values for that session).
- **Linux:** runs with `--network=host` so `http://localhost:11434/v1` reaches a local host LLM directly. On SELinux Enforcing hosts, uses `--security-opt label=disable` by default so shared host directories (`--hf-cache`, `--docs`) are never relabeled (set `SELINUX_RELABEL=1` to opt into `:Z`).
- **Windows:** publishes `-p <port>:<port>` so Gradio is reachable at `http://localhost:<port>`. To reach an LLM server running on the Windows host (e.g. Ollama), use `http://host.docker.internal:11434/v1` (Docker Desktop) or `http://host.containers.internal:11434/v1` (Podman Desktop).

---

## Manual / Advanced CLI Workflow

If you prefer driving individual scripts directly (e.g. for automation, scripting, or custom configs) instead of `launch.py`:

### 1. Download Local Models

If you are using local embeddings or reranking, selectively download only the models you need to `~/.cache/huggingface/hub`:

```bash
# Download only what is configured in extraction/config.json + chatbot/config.json
python download_models.py --from-config

# Or pick a named profile (default when no flags are passed: recommended)
python download_models.py --profile recommended
python download_models.py --list-profiles

# Or download a specific model (add --dry-run to preview)
python download_models.py --embedding ibm-granite/granite-embedding-97m-multilingual-r2
python download_models.py --reranker answerdotai/answerai-colbert-small-v1
```

| Profile | Embedding model | Reranker model | Notes |
|---|---|---|---|
| `recommended` *(default)* | `ibm-granite/granite-embedding-97m-multilingual-r2` | `answerdotai/answerai-colbert-small-v1` (`late_interaction`) | 200+ langs, 32K ctx, fast English CPU reranking (~520 MB) |
| `english-fast` | `sentence-transformers/all-MiniLM-L6-v2` | `answerdotai/answerai-colbert-small-v1` (`late_interaction`) | Fastest CPU indexing & query on English corpora (~220 MB) |
| `multilingual` | `ibm-granite/granite-embedding-97m-multilingual-r2` | `VAGOsolutions/SauerkrautLM-Multi-ModernColBERT` (`late_interaction`) | Full multilingual embed + 7-lang EU rerank (~990 MB; slow on CPU) |
| `cross-encoder` | `sentence-transformers/all-MiniLM-L6-v2` | `BAAI/bge-reranker-v2-m3` (`cross_encoder`) | Legacy cross-encoder stack (~2.3 GB) |

> **Offline use:** the chatbot runs with `HF_HUB_OFFLINE=1` by default, so models must be downloaded before first use. If a configured model is missing from cache, startup prints the exact `download_models.py` command to fetch it. Skip this step if you use API-based embeddings (`embedding.type: "api"`) and `reranker: null`.

### 2. Extract Documentation

```bash
cd extraction
cp config.example.json config.json
# Edit config.json: set project_name, output_dir, and module paths
python process_docs.py --config config.json
```

**Expected output** (in `output_dir`):
- `chromadb/` — self-contained ChromaDB vector, text, and metadata store (used by both RAG and Agentic modes)
- `statistics.json` — extraction stats (pass `--export-jsonl` to also dump `{project_name}_docs.jsonl` for debugging)

### 3. Configure the Chatbot

```bash
cd ../chatbot
cp config.example.json config.json
# Edit config.json: set project_name, chromadb_path, llm endpoint
```

### 4. Run the Chatbot

```bash
# Interactive terminal (RAG mode, default)
python chatbot.py

# Agentic mode (deepagents harness, multi-hop page browsing, see Configuration)
python chatbot.py --mode agentic

# Web interface (Gradio) — all configured modes available via UI toggle
python chatbot.py --web

# Single question
python chatbot.py --question "How do I create a mesh?"

# With filters
python chatbot.py --question "How do I create a mesh?" --module MODULE_A --type user
```

## Configuration

### Extraction Config (`extraction/config.json`)

```json
{
  "project_name": "my_project",
  "output_dir": "./my_project_docs_extracted",
  "use_token_chunking": false,

  "modules": {
    "MODULE_A": {
      "description": "What this module does",
      "dev_path": "./module_a/html",
      "user_path": "./module_a/html_gui",
      "url_for_sources_citation": "https://docs.myproject.org/module_a/html"
    }
  },

  "embedding": {
    "model": "all-MiniLM-L6-v2",
    "type": "local",
    "base_url": null,
    "api_key": null
  },

  "chunking": {
    "max_tokens": 254,
    "overlap_tokens": 50
  },

  "quality": {
    "min_score": 0.3,
    "min_word_count": 50
  }
}
```

- `dev_path` — API reference / developer docs (Doxygen `html/`)
- `user_path` — tutorials / user guides (Sphinx `_build/html/`)
- `url_for_sources_citation` — optional base URL of the directory containing the HTML files, no trailing slash. Source links become `base_url/filename.html`. To find the right value, open any page of the online docs and remove the filename: e.g. `https://docs.salome-platform.org/latest/tui/SHAPER/classModelAPI__Feature.html` → `https://docs.salome-platform.org/latest/tui/SHAPER`. When omitted, sources show the local filename only.
- Both paths are optional per module; omit either if not applicable
- `embedding.type: "local"` — runs `sentence-transformers` locally (default)
- `embedding.type: "api"` — calls an OpenAI-compatible embeddings endpoint; fill in `base_url` and `api_key`
- `embedding.model` **must be identical** in both `extraction/config.json` and `chatbot/config.json` — the extractor records the model in the ChromaDB and the chatbot refuses to start on a mismatch (or, for older databases, on a vector-dimension mismatch)

### Chatbot Config (`chatbot/config.json`)

```json
{
  "project_name": "my_project",
  "chromadb_path": "../extraction/my_project_docs_extracted/chromadb",
  "_comment_chromadb_path": "Update my_project to match project_name and output_dir from extraction/config.json",

  "llm": {
    "base_url": "http://localhost:8080/v1",
    "model": "mistral",
    "api_key": "dummy"
  },

  "embedding": {
    "model": "all-MiniLM-L6-v2",
    "type": "local",
    "base_url": null,
    "api_key": null
  },

  "reranker": {
    "model": "answerdotai/answerai-colbert-small-v1",
    "type": "late_interaction"
  },

  "agentic": {
    "max_chars_per_page": 8000,
    "max_steps": 20
  },

  "bm25_enabled": true,
  "title_boost_enabled": true,
  "hyde_enabled": false
}
```

**LLM endpoints:**

| Provider | `base_url` | `api_key` |
|---|---|---|
| Ollama (local) | `http://localhost:11434/v1` | `"dummy"` |
| OpenAI | `https://api.openai.com/v1` | your key |
| Mistral | `https://api.mistral.ai/v1` | your key |
| Any OpenAI-compatible | your endpoint | your key |

**Reranker:** set to `null` or remove the block to disable reranking (faster, lower quality). Two `type`s: `late_interaction` (default, ColBERT-style MaxSim scoring via `sentence-transformers` `MultiVectorEncoder`, `answerdotai/answerai-colbert-small-v1` — requires `sentence-transformers >= 6.0`) or `cross_encoder` (`BAAI/bge-reranker-v2-m3`). Measured on the SHAPER eval set: quality is a wash between the two, `late_interaction` cuts average answer latency roughly in half (see `notes/late_interaction_reranker_eval_230826.md`).

**Agentic mode:** set `agentic` to `null` or remove the block to disable (use `{}` to enable with defaults). When enabled, the web UI and `--mode agentic` CLI flag become available. Requires the `deepagents` package (`pip install deepagents`, included in `requirements.txt`). Uses LangChain's [deepagents](https://github.com/langchain-ai/deepagents) tool-calling loop: the LLM decides for itself how many search/read cycles to run, bounded by `agentic.max_steps` (default `20`, mapped to the LangGraph recursion limit). `search_sections_tool` returns up to `agentic.section_top_n` (default `5`) reranked, fully-reconstructed doc sections with their text inline, sharing `agentic.section_char_budget` characters (default `15000`); `read_page_tool` reconstructs a whole page from ChromaDB chunks (capped at `agentic.max_chars_per_page`) as an escape hatch.

**BM25 hybrid retrieval:** on by default (`bm25_enabled: true`) — fuses keyword search (BM25) with vector search via Reciprocal Rank Fusion, in RAG mode's standard (non-deep-dive) path. Loaded directly from ChromaDB at startup. `title_boost_enabled` (also on by default) adds a third RRF list scoring chunk titles only, collapsed to one hit per page — far more precise for entity-lookup questions; requires `bm25_enabled`.

**HyDE retrieval:** set `hyde_enabled: true` to have an LLM write a short hypothetical documentation passage per question and embed *that* (instead of the raw question) for the vector search — helps when questions are phrased very differently from how the docs word things. Costs one extra LLM call per question; BM25 and reranking still use the real question. Opt-in, off by default.

**Runtime toggles:** BM25, HyDE and the reranker each have a web-UI checkbox and a terminal command (`bm25`, `hyde`, `reranker`). All three are gated the same way — the config flag must be `true` at startup for the feature to load (BM25 and the reranker default to `true`), and the toggle can then only turn it **off**. Every answer reports which stages actually ran.

**Deep Dive caveat:** Deep Dive mode runs its own retrieve-and-summarize pipeline that **bypasses BM25, HyDE and reranking entirely.** The web UI hides those controls while Deep Dive is on and the terminal warns when you enable it, so the bypass is never silent.

## Features

### Extraction Pipeline

**Token-Aware Chunking** (`use_token_chunking: true`):
- Uses the embedding model's own tokenizer and input limit (`max_seq_length`; 256 tokens for `all-MiniLM-L6-v2`, whose 384 is the vector dimension, not the input length)
- `chunking.max_tokens` is clamped to that limit minus the 2 special tokens (254 for MiniLM); omit it to use the limit
- Prevents silent truncation during embedding
- More accurate but slower — use `false` for large datasets

**Quality Scoring:**
```
score = min(word_count / 200, 1.0)
      + 0.1 if has_title
      + 0.1 if word_count > 50
      + 0.1 if word_count > 100

Filter: score >= 0.3
```

**Parent Document Tracking:**
- Every chunk records its source document (`parent_doc_id`)
- Enables parent-expansion retrieval strategies

### Chatbot Pipeline

Two modes are available and can be selected per-question from the web UI or via `--mode` in the CLI.

**RAG mode (default):**
```
[HyDE, if enabled: LLM writes a hypothetical passage from the question]
        ↓
Vector retrieval (large K), on the HyDE passage if enabled, else the raw question
        ↓
[BM25 keyword search, if enabled — fused with vector results via Reciprocal Rank Fusion]
        ↓
Cross-encoder reranking (scores against the real question, never the HyDE passage)
        ↓
LLM answer generation
```

**Agentic mode:**
```
deepagents agent given two tools: search_sections, read_page
        ↓
search_sections returns the top-N reconstructed doc sections (reranked,
one per section, sharing agentic.section_char_budget) with their text
inline; read_page is a whole-page escape hatch
        ↓
Agent decides for itself how many search → read cycles to run,
bounded by agentic.max_steps (default 20) — real multi-hop browsing,
e.g. can follow a cross-reference found mid-read
        ↓
LLM final answer
```

Agentic mode derives its page catalog and `read_page_tool` directly from ChromaDB — no raw HTML files or local filepaths are needed at query time, making the `chromadb/` directory completely self-contained and portable. `read_page_tool` only accepts page identifiers present in the ChromaDB catalog (rejecting anything else).

**Response Styles:**

| Style | Temperature | Chunks | Deep Dive |
|---|---|---|---|
| Precise (default) | 0.0 | 40 | No |
| Balanced | 0.2 | 50 | No |
| Comprehensive | 0.1 | 60 | Yes |

**Deep Dive Mode:**
- Retrieves 60 chunks, batches them (10 per batch)
- Multiple LLM calls: per-batch summaries + final synthesis
- Use for complex, multi-part questions

### Terminal Interface

```
Commands in interactive mode:
  mode:rag             - Switch to RAG mode (vector retrieval)
  mode:agentic         - Switch to Agentic mode (deepagents, multi-hop browsing)
  module:MODULE_A      - Filter by module (RAG only)
  type:dev             - Filter developer docs only (RAG only)
  type:user            - Filter user docs only (RAG only)
  deep                 - Toggle Deep Dive mode (RAG only)
  reranker             - Toggle configured reranker on/off (RAG only)
  topn:<n>             - Set top-N docs kept after rerank (RAG only)
  hyde                 - Toggle HyDE on/off (RAG only)
  agentic:chars:<n>    - Set max chars read per page (Agentic only)
  agentic:maxsteps:<n> - Set the agent step budget (Agentic only)
  clear                - Clear all filters
  stats                - Show database statistics (RAG only)
  exit                 - Exit
```

### Python API

Run from inside the `chatbot/` directory:

```python
from core import ChatbotConfig, DocumentationChatbot, AgenticChatbot

config = ChatbotConfig.load("config.json")

# --- RAG mode ---
chatbot = DocumentationChatbot(config)

result = chatbot.ask("How do I create a mesh?")
print(result['answer'])
print(result['sources'])

result = chatbot.ask(
    "Show mesh generation examples",
    module="MODULE_A",
    doc_type="user"
)

result = chatbot.ask(
    "Explain the full workflow",
    deep_dive=True,
    k=70,
    temperature=0.1,
    max_tokens=3000
)

result = chatbot.ask(
    "How do I create a mesh?",
    reranker_enabled=True,  # disable at runtime to skip reranking
    top_n=10,               # override config.top_n_after_rerank
    hyde_enabled=True,      # override config.hyde_enabled (requires hyde_enabled: true at startup)
)

stats = chatbot.get_stats()
print(f"Modules: {stats['available_modules']}")

# --- Agentic mode (requires config.agentic to be set) ---
agentic = AgenticChatbot(config)

result = agentic.ask("How do I create a mesh?", max_steps=8)  # override config.agentic.max_steps
print(result['answer'])
print(result['filters']['steps_used'])
print(result['filters']['grounded'])  # False if the agent answered without reading any page
for source in result['sources']:
    print(f"  - {source['title']} ({source['module']}/{source['doc_category']})")
```

Both `.ask()` methods return the same dict shape: `{answer, sources, filters, error}`.

## Evaluation & Benchmarking

### Overview

The evaluator suite provides comprehensive testing and analysis of RAG and Agentic chatbot modes. It includes:

- **Base Evaluator** — Core evaluation metrics (Correctness, Relevance, Groundedness, Retrieval Relevance)
- **Benchmark Suite** — Automated testing across multiple hyperparameter configurations
- **Analysis Tools** — Detailed results analysis with graphs and per-question/tag breakdowns

### Step 1: Configure the Base Evaluator

```bash
cd evaluator/base

# Copy configuration template
cp config.example.json config.json

# Edit config.json to set:
# - chatbot_path: relative path to your chatbot directory (e.g., "../../chatbot")
```

The base evaluator configuration defines:
- `chatbot_path` — Path to the chatbot directory for running evaluations
- `evaluator_options` — Additional LLM settings for scoring

### Step 2: Configure the Test Dataset

The test questions are defined in `evaluator/base/dataset.json`. Each question can include tags for categorization:

```json
[
  {
    "inputs": {"question": "How do I create a mesh?"},
    "outputs": {"answer": "Expected answer or reference"},
    "tags": ["code", "tutorial", "mesh"]
  }
]
```

Edit this file to add or modify test questions. Tags help group results by theme in the analysis.

### Step 3: Run Base Evaluator

Evaluate all questions in the dataset directly:

```bash
cd evaluator/base
python evaluator.py
```

This:
- Loads all questions from `dataset.json`
- Runs the chatbot in both RAG or Agentic mode accordingly to the config file
- Scores each answer using the evaluation metrics
- Saves results to `evaluation_results.json`

### Evaluation Metrics

All evaluations use LLM-based scoring (0-10 scale):

- **Correctness** — Factual accuracy of the answer
- **Relevance** — Overall relevance to the question
- **Groundedness** — Answers grounded in retrieved documents (RAG only)
- **Retrieval Relevance** — Quality of retrieved documents (RAG only)

Each metric includes:
- `score` — Numeric score (0-10)
- `explanation` — Reasoning behind the score

### Base Evaluator Results

Results are saved to `evaluation_results.json` with structure:

```json
[
  {
    "question": "How do I create a mesh?",
    "mode": "rag",
    "generated_answer": "You can create a mesh by...",
    "evaluations": {
      "correctness": {"score": 8.5, "explanation": "..."},
      "relevance": {"score": 9.0, "explanation": "..."}
    }
  }
]
```

---

### Step 4: Configure Benchmark Hyperparameters

For systematic testing across multiple configurations:

```bash
cd evaluator/benchmark

# Copy benchmark configuration template
cp benchmark_config.example.json benchmark_config.json
```

Edit `benchmark_config.json` to define which modes and hyperparameters to test — every combination of the values below is run (a full cross-product), so each extra value multiplies the total run count:

```json
{
  "modes": ["rag", "agentic"],
  "rag_hyperparams": {
    "k": [3, 5, 10],
    "temperature": [0.3, 0.7],
    "reranker_enabled": [true, false],
    "top_n": [5, 10],
    "deep_dive": [false],
    "hyde_enabled": [false],
    "bm25_enabled": [true, false],
    "title_boost_enabled": [true]
  },
  "agentic_hyperparams": {
    "temperature": [0.7],
    "max_steps": [4, 6, 8],
    "max_chars_per_page": [8000]
  }
}
```

`hyde_enabled`, `bm25_enabled` and `title_boost_enabled` are RAG retrieval-pipeline toggles (see `chatbot/config.json`'s comments for what each does); `max_steps` is the agentic mode's agent step budget, and `max_chars_per_page` is how much of each page it reads. With the values above, this generates **48 RAG configurations** and **3 Agentic configurations** (all combinations), each tested against every question — prefer varying one or two dimensions at a time to keep run counts manageable.

### Step 5: Run Benchmarks

```bash
cd evaluator/benchmark

# Validate setup
python3 benchmark.py --help

# Quick test (2 questions)
python3 benchmark.py --limit 2

# Full test (all questions)
python3 benchmark.py

# Compare with previous results
python3 benchmark.py --compare
```

Which modes run is controlled by `benchmark_config.json`'s `"modes"` key (above), not a CLI flag.

### Benchmark Results Format

Benchmark results are saved to `benchmark_results/benchmark_YYYYMMDD_HHMMSS.json` with structure:

```json
{
  "metadata": {
    "timestamp": "20260407_120000",
    "benchmark_config": { "modes": ["rag", "agentic"], "rag_hyperparams": {...}, "agentic_hyperparams": {...} },
    "total_questions": 13,
    "workers": 1,
    "timeout_seconds": null
  },
  "results": [
    {
      "mode": "rag",
      "configuration": {"k": 5, "temperature": 0.3, "reranker_enabled": true, "top_n": 10},
      "average_scores": {"correctness": 7.2, "relevance": 7.5, ...},
      "average_request_time": 24.658,
      "questions": [
        {
          "question_id": 1,
          "question": "How do I create a mesh?",
          "tags": ["Py", "Sampler", "easy", "En"],
          "evaluations": {"correctness": {"score": 8.0}, ...},
          "request_time": 24.658
        }
      ]
    }
  ]
}
```

### Step 6: Analyze Results and Generate Graphs

```bash
cd evaluator/benchmark

# Analyze latest results
python3 analyze_results.py --latest

# Generate visualization graphs
python3 analyze_results.py --latest --graphs

# List all benchmark results
python3 analyze_results.py --list

# Analyze specific file
python3 analyze_results.py benchmark_results/benchmark_20260407_120000.json
```

The analysis tool generates:

- **Summary table** — Average scores for all configurations
- **Per-question analysis** — Best/worst configurations per question
- **Mode comparison** — RAG vs Agentic across all metrics
- **Metric statistics** — Min/max/average per metric
- **Graphs** (with `--graphs` flag):
  - Scores by question (bar chart comparing all metrics)
  - Metric distributions (histograms showing score spread)
  - Scores by tag (grouped bar chart showing performance by question theme)

Graphs are saved in the `graphs/` folder.



## Troubleshooting

**"No HTML files found"**
- Verify that `dev_path` / `user_path` point to actual HTML directories
- Check the path is relative to the working directory when running `process_docs.py`

**"ChromaDB not found"**
- Run the extractor first: `cd extraction && python process_docs.py --config config.json`
- Check `chromadb_path` in `chatbot/config.json` matches the extraction `output_dir`

**Retrieval returns wrong results**
- Most likely cause: embedding model mismatch between extraction and chatbot configs
- The `embedding.model` must be identical in both `extraction/config.json` and `chatbot/config.json`

**"Connection refused" (LLM endpoint)**
```bash
curl http://localhost:8080/v1/models  # check endpoint is running
ollama serve                          # if using Ollama
```

**Web interface not loading**
```bash
python chatbot.py --web --port 7861  # try a different port
```

## Development

### Running Tests

```bash
python -m pytest tests/ -v
```

### Adding a Module

Add an entry to `extraction/config.json` under `modules` and re-run the extractor:

```json
"modules": {
  "NEW_MODULE": {
    "description": "What this module does",
    "dev_path": "./new_module/html",
    "url_for_sources_citation": "https://docs.myproject.org/new_module/html"
  }
}
```

The chatbot detects available modules automatically from the database at startup.

## Dependencies

- Python 3.8+
- `beautifulsoup4` — HTML parsing
- `markdownify` — HTML → Markdown (code block preservation)
- `chromadb` — vector database
- `sentence-transformers` — embeddings and reranking
- `langchain` — RAG framework
- `rank_bm25` — BM25 keyword retrieval (optional, only used if `bm25_enabled: true`)
- `deepagents` — Agentic mode (required if `agentic` block is configured)
- `gradio` — web interface
- `transformers` — token-aware chunking (recommended)

Any OpenAI-compatible LLM endpoint (OpenAI, Mistral, Ollama, local models).

See [requirements.txt](requirements.txt) for exact versions.

## RAG vs Agentic — When to Use Which

| | RAG (no reranker) | RAG (+ reranker) | Agentic |
|---|---|---|---|
| **Retrieval** | Vector similarity search | Vector search + reranker (+ optional BM25/HyDE) | Keyword search, agent-directed |
| **Context** | Chunks (sub-page fragments) | Chunks, re-scored and expanded | Full pages, read across as many hops as the agent decides |
| **LLM calls** | 1 (+1 if HyDE enabled) | 1 (+1 if HyDE enabled) | Variable, bounded by `max_steps` (default 20) |
| **Local inference** | Embeddings only | Embeddings + reranker (slow with `cross_encoder`, ~2x faster with `late_interaction`) | None beyond the LLM |
| **Latency** | Fast | Can be slower than Agentic | Variable, less predictable than RAG |
| **Maturity** | Established | Established | Established |

**Prefer RAG when:**
- Your questions target specific facts buried inside long pages (chunk-level retrieval wins)
- You want module/type filtering
- You don't need the reranker and want the lowest latency

**Prefer Agentic when:**
- Your questions need real multi-hop browsing (e.g. read a class page, follow a cross-referenced method)
- You want more transparent sourcing — the LLM explicitly chooses which pages to read
- You don't want to maintain a ChromaDB (lighter setup for quick experiments)
- RAG retrieval returns irrelevant chunks (e.g. poor embedding alignment with your docs)
- You're comfortable with less predictable latency/cost than RAG's fixed shape

## FAQ

### What does this repository do?
It turns any HTML technical documentation (user guides, API references, help sites) into an interactive Q&A chatbot with source citations. You index your HTML once into a local ChromaDB database, then query it through a Gradio web UI or terminal UI using any OpenAI-compatible LLM (local Ollama, OpenAI, Mistral, corporate endpoints, etc.).

### How do I quick-start?
Install dependencies in a virtual environment and run `python launch.py` (see [Quick Start](#quick-start)):
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python launch.py
```
From the menu, set your LLM endpoint under **Settings**, download models under **Models**, extract your HTML folder under **Extract**, and start chatting under **Chat**. You can also run the same launcher in a container via `./run-container.sh` (Linux) or `.\run-container.ps1` (Windows).

### What documentation formats are supported?
Any HTML documentation (`.html` / `.htm`), with built-in structure-aware parsing for **Sphinx**, **Doxygen** (including per-symbol API chunking), and **MadCap Flare**, plus a generic HTML fallback.

### Which LLMs can I use?
Any OpenAI-compatible `/v1` API — local models via **Ollama** (`http://localhost:11434/v1`), vLLM, llama.cpp, LiteLLM, or hosted APIs like OpenAI and Mistral.

### What is the difference between RAG and Agentic mode?
- **RAG mode (default):** Fast, single-shot retrieval (vector search + BM25 + reranking) followed by one LLM call. Best for factual lookups and lowest latency.
- **Agentic mode:** The LLM actively searches sections and reads full pages across multiple steps. Best for complex or multi-hop questions that span several pages.

### Where is the `config.json` used by the chatbot?
It depends on how you launch it:
- **Direct CLI (`chatbot/chatbot.py`):** Reads `chatbot/config.json` by default (gitignored; copy from `chatbot/config.example.json`), or any file passed with `--config <path>`.
- **Interactive launcher (`launch.py`):** Does **not** read `chatbot/config.json`. It builds the chatbot config dynamically from your saved launcher profile and selected ChromaDB(s). The profile is stored at:
  - Native host: `~/.config/rag_and_chatbot/profile.json`
  - Inside container: `/data/profile.json`
  - Custom override: `$RAG_LAUNCHER_PROFILE`

### Do I need Docker or Podman to use `launch.py`?
No. `launch.py` runs natively in a standard Python virtual environment (`pip install -r requirements.txt && python launch.py`) on Linux, macOS, and Windows. The container wrappers (`run-container.sh` / `run-container.ps1`) are optional.

### Do I need to keep the original HTML documentation after extraction?
No. The generated `chromadb/` directory is self-contained and powers RAG, BM25, and Agentic modes on its own. Mounting or keeping the raw HTML folder is optional — it only enables clickable `/local-docs/<corpus>/` links in the Gradio web UI. Without it, sources still display with collapsible text excerpts from ChromaDB.

### Can I run completely offline or reuse an existing Hugging Face cache?
Yes. The chatbot sets `HF_HUB_OFFLINE=1` at runtime so it never downloads weights during a query. Pre-download models once using `python download_models.py --profile recommended` (or via `launch.py` → **Models**), and point `HF_HOME` (or `--hf-cache` / `-HfCache` in containers) to your existing cache directory.

### Why did the chatbot refuse to start with an embedding mismatch error?
A ChromaDB must be queried with the exact same embedding model that was used to extract it. `launch.py` reads the recorded `embedding_model` from ChromaDB metadata automatically; if you use `chatbot/config.json` directly, make sure `embedding.model` matches `extraction/config.json`.

### How do I reach a local LLM (e.g. Ollama) from inside the container?
- **Linux (`run-container.sh`):** Runs with `--network=host`, so `http://localhost:11434/v1` reaches your host LLM directly.
- **Windows (`run-container.ps1`):** Use `http://host.docker.internal:11434/v1` (Docker Desktop) or `http://host.containers.internal:11434/v1` (Podman Desktop).

### How do I use a custom / corporate TLS CA certificate for my LLM endpoint?
Configure **LLM SSL cert file** in `launch.py` → **Settings** (or set `llm.ssl_cert_file` in `chatbot/config.json`, or pass `--cert` / `-Cert` to the container wrapper). The launcher isolates this certificate to LLM/judge API calls so it never breaks public HTTPS downloads from Hugging Face.

### Which embedding and reranker profile should I choose?
- **`recommended` (default):** `ibm-granite/granite-embedding-97m-multilingual-r2` + `answerdotai/answerai-colbert-small-v1` — 200+ languages, 32K context (no truncation), and fast CPU reranking.
- **`english-fast`:** `sentence-transformers/all-MiniLM-L6-v2` + `answerdotai/answerai-colbert-small-v1` — smallest download (~220 MB) and fastest CPU indexing for English corpora.
- **`multilingual`:** Granite R2 + `VAGOsolutions/SauerkrautLM-Multi-ModernColBERT` — full multilingual reranking (slower on CPU; best with GPU or non-English queries).
