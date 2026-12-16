"""
Web interface for Documentation Chatbot using Gradio
Handles web UI, formatting, and Gradio-specific logic
"""

import os
from pathlib import Path
import re
from typing import Callable, Dict, List, Optional
from urllib.parse import quote
import gradio as gr

# Handle both package and direct script execution
try:
    from ..core import DocumentationChatbot, ChatbotConfig
except ImportError:
    from core import DocumentationChatbot
    from core.config import ChatbotConfig


class WebUI:
    """Gradio web interface for documentation chatbot"""

    def __init__(
        self,
        chatbot: DocumentationChatbot,
        agentic_chatbot=None,
        corpus_manager=None,
        docs_dirs: Optional[Dict[str, str]] = None,
        on_save_defaults: Optional[Callable[[dict], str]] = None,
    ):
        """
        Initialize web UI

        Args:
            chatbot: DocumentationChatbot instance
            agentic_chatbot: Optional AgenticChatbot instance (deepagents-backed)
            corpus_manager: Optional CorpusManager for multi-corpus switching
            docs_dirs: Optional mapping of corpus_name -> local HTML docs directory
                       to serve statically at /local-docs/<corpus>/ for clickable links
            on_save_defaults: Optional callback receiving a dict of current sidebar values
                              and returning a status message (used by launch.py to persist
                              defaults to profile.json)
        """
        self.chatbot = chatbot
        self.agentic_chatbot = agentic_chatbot
        self.corpus_manager = corpus_manager
        self.on_save_defaults = on_save_defaults
        self._docs_dirs: Dict[str, Path] = {}
        if docs_dirs:
            for name, raw_dir in docs_dirs.items():
                if not raw_dir:
                    continue
                p = Path(raw_dir).expanduser().resolve()
                if p.is_dir():
                    self._docs_dirs[name] = p

    def _active_corpus_key(self, selected_corpus: Optional[str] = None) -> str:
        if selected_corpus:
            return selected_corpus
        if self.corpus_manager is not None:
            return self.corpus_manager.default_corpus
        return getattr(getattr(self.chatbot, "config", None), "project_name", "docs")

    def _source_link_url(self, raw_url: str, corpus_name: Optional[str]) -> Optional[str]:
        """Resolve a source's `url` into a browser-clickable HTTP/relative URL, or None."""
        if not raw_url:
            return None
        stripped = raw_url.strip()
        if stripped.startswith(("http://", "https://")):
            return stripped

        key = self._active_corpus_key(corpus_name)
        docs_dir = self._docs_dirs.get(key)
        if docs_dir is None:
            return None

        # Split optional #anchor and normalize relative path safely inside docs_dir
        file_part, sep, anchor = stripped.partition("#")
        rel = file_part.lstrip("/")
        if rel.startswith("./"):
            rel = rel[2:]

        candidates = [rel]
        if not rel.startswith("content/"):
            candidates.append(f"content/{rel}")

        for cand in candidates:
            target = (docs_dir / cand).resolve()
            try:
                target.relative_to(docs_dir)
            except ValueError:
                continue
            if target.is_file():
                encoded_corpus = quote(key, safe="")
                encoded_path = quote(cand, safe="/")
                anchor_suffix = f"#{quote(anchor, safe='')}" if sep and anchor else ""
                return f"/local-docs/{encoded_corpus}/{encoded_path}{anchor_suffix}"

        return None

    @staticmethod
    def _clean_excerpt(text: str, max_chars: int = 800) -> str:
        """Reflow BS4 single-newline-per-inline-tag artifacts while keeping paragraphs & code fences."""
        text = text.strip()
        if not text:
            return ""
        # Split on fenced code blocks so code formatting stays untouched
        parts = re.split(r"(```[\s\S]*?```)", text)
        cleaned_parts = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                cleaned_parts.append(part.strip())
                continue
            paragraphs = re.split(r"\n{2,}", part)
            reflowed = []
            for para in paragraphs:
                line = re.sub(r"\s*\n\s*", " ", para).strip()
                line = re.sub(r"\s+([,.;:!?])", r"\1", line)
                line = re.sub(r"\(\s+", "(", line)
                line = re.sub(r"\s+\)", ")", line)
                line = re.sub(r" {2,}", " ", line)
                if line:
                    reflowed.append(line)
            if reflowed:
                cleaned_parts.append("\n\n".join(reflowed))

        cleaned = "\n\n".join(cleaned_parts)
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."
        return cleaned.replace("</details>", "&lt;/details&gt;")

    def _resolve_chatbots(self, selected_corpus: Optional[str] = None):
        """Return (chatbot, agentic_chatbot) for the selected corpus without mutating self."""
        if self.corpus_manager is not None and selected_corpus:
            return self.corpus_manager.get(selected_corpus)
        return self.chatbot, self.agentic_chatbot

    def _format_answer_markdown(self, result: dict, corpus_name: Optional[str] = None) -> str:
        """
        Format answer as markdown for Gradio

        Args:
            result: Result dict from chatbot.ask()
            corpus_name: Active corpus name for resolving optional local HTML links

        Returns:
            Markdown-formatted answer string
        """
        if result.get("error"):
            return f"**Error:** {result['error']}"

        answer = result.get("answer", "")
        sources = result.get("sources", [])
        filters = result.get("filters", {})

        # Surface a groundedness warning before anything else — Agentic reports
        # grounded=False when the agent answered without ever reading a page, i.e.
        # straight from the model's parametric knowledge rather than the docs.
        if filters.get("grounded") is False:
            answer = (
                "> **Warning:** this answer was produced without reading any documentation "
                "page, so it may come from the model's own knowledge rather than the docs.\n\n"
                + answer
            )

        # Add sources section
        if sources:
            answer += "\n\n---\n**Sources:**\n"
            modules_used = set()

            for i, source in enumerate(sources[:5], 1):
                title = source.get("title", "Unknown")
                url = source.get("url", "")
                mod = source.get("module", "?")
                dtype = source.get("doc_category", "?")
                modules_used.add(mod)

                href = self._source_link_url(url, corpus_name)
                if href:
                    answer += f"{i}. [{mod}/{dtype}] [{title}]({href})\n"
                else:
                    loc = f" (`{url}`)" if url else ""
                    answer += f"\n**{i}. [{mod}/{dtype}] {title}**{loc}\n"
                    raw_excerpt = source.get("full_content") or source.get("content") or ""
                    excerpt = self._clean_excerpt(raw_excerpt)
                    if excerpt:
                        quoted = "\n".join(f"> {ln}" if ln else ">" for ln in excerpt.splitlines())
                        answer += (
                            "\n<details>\n<summary>View excerpt</summary>\n\n"
                            f"{quoted}\n\n"
                            "</details>\n\n"
                        )

            if len(modules_used) > 1:
                answer += f"\n*Uses {len(modules_used)} modules: {', '.join(sorted(modules_used))}*"

        # Retrieval / agent pipeline summary — makes it visible which stages actually ran
        # rather than which checkboxes happened to be ticked.
        notes = []
        if filters.get("deep_dive"):
            notes.append("Deep Dive mode (batch summarization then synthesis)")
            bypassed = filters.get("bypassed_by_deep_dive")
            if bypassed:
                pretty = {"reranker": "reranking", "hyde": "HyDE", "bm25": "BM25 hybrid retrieval",
                          "title_boost": "title/identifier boost"}
                names = ", ".join(pretty.get(b, b) for b in bypassed)
                notes.append(f"**{names} skipped** — Deep Dive uses its own retrieval path")
        else:
            stages = [name for key, name in
                      (("bm25", "BM25 hybrid"), ("title_boost", "title boost"),
                       ("hyde", "HyDE"), ("reranker", "reranker"))
                      if filters.get(key)]
            if stages:
                notes.append("Retrieval: " + " + ".join(stages))
        if filters.get("context_docs") is not None:
            notes.append(
                f"Context: {filters['context_docs']} documents, "
                f"{filters.get('context_chars', 0):,} characters"
            )
        if filters.get("rounds_used") is not None:
            notes.append(f"Agentic rounds used: {filters['rounds_used']}")
        if filters.get("steps_used") is not None:
            notes.append(f"Agent steps used: {filters['steps_used']}")

        if notes:
            answer += "\n\n" + "\n".join(f"*{n}*" for n in notes)

        return answer

    def _handle_message(
        self,
        message: str,
        history: List,
        mode: str,
        # RAG params
        module_filter: str,
        doc_type_filter: str,
        response_style: str,
        deep_dive: bool,
        search_depth: int,
        reranker_enabled: bool,
        top_n: int,
        hyde_enabled: bool,
        bm25_enabled: bool,
        answer_length: int,
        # Agentic params
        max_chars_per_page: int,
        max_steps: int,
        selected_corpus: Optional[str] = None,
    ) -> str:
        """Handle incoming chat message."""
        active_chatbot, active_agentic = self._resolve_chatbots(selected_corpus)

        if mode == "Agentic" and active_agentic is not None:
            try:
                result = active_agentic.ask(
                    message,
                    max_steps=max_steps,
                    max_tokens=answer_length,
                )
                return self._format_answer_markdown(result, corpus_name=selected_corpus)
            except Exception as e:
                return f"**Error:** {str(e)}"

        try:
            module = module_filter if module_filter != "All" else None
            doc_type = doc_type_filter if doc_type_filter != "All" else None

            # Temperature comes from the style preset; k and deep_dive from explicit controls.
            # The "Config default" style passes None so config.temperature applies.
            style_config = ChatbotConfig.RESPONSE_STYLES.get(response_style, {})
            temperature = style_config.get("temperature")

            result = active_chatbot.ask(
                message,
                module=module,
                doc_type=doc_type,
                deep_dive=deep_dive,
                k=search_depth,
                temperature=temperature,
                max_tokens=answer_length,
                reranker_enabled=reranker_enabled,
                top_n=top_n,
                hyde_enabled=hyde_enabled,
                bm25_enabled=bm25_enabled,
            )

            return self._format_answer_markdown(result, corpus_name=selected_corpus)

        except Exception as e:
            return f"**Error:** {str(e)}"

    def _handle_save_defaults(
        self,
        search_depth: int,
        deep_dive: bool,
        bm25_enabled: bool,
        reranker_enabled: bool,
        top_n: int,
        hyde_enabled: bool,
        response_style: str,
        answer_length: int,
        max_chars_per_page: int,
        max_steps: int,
    ) -> str:
        """Persist current sidebar values via the injected `on_save_defaults` callback."""
        if self.on_save_defaults is None:
            return ""
        style_cfg = ChatbotConfig.RESPONSE_STYLES.get(response_style, {})
        payload = {
            "search_depth": int(search_depth),
            "deep_dive": bool(deep_dive),
            "top_n": int(top_n),
            "bm25_enabled": bool(bm25_enabled) if self.chatbot.bm25_index is not None else None,
            "reranker_enabled": bool(reranker_enabled) if self.chatbot.reranker is not None else None,
            "hyde_enabled": bool(hyde_enabled) if self.chatbot.hyde_llm is not None else None,
            "temperature": style_cfg.get("temperature"),
            "max_tokens": int(answer_length),
            "max_chars_per_page": int(max_chars_per_page),
            "max_steps": int(max_steps),
        }
        try:
            return self.on_save_defaults(payload)
        except Exception as e:
            return f"**Error saving defaults:** {e}"

    def update_button_text(theme):
        return "Switch to Light Mode" if theme == "dark" else "Switch to Dark Mode"

    def _build_gradio_interface(self) -> gr.Blocks:
        """
        Build Gradio interface

        Returns:
            Gradio Blocks interface
        """
        # Example questions with new parameter format
        # [question, module, doc_type, response_style, search_depth, answer_length]
        examples = []

        cfg = self.chatbot.config
        project = cfg.project_name
        k_default = cfg.k_standard

        # Build interface
        has_agentic = self.agentic_chatbot is not None
        has_reranker = self.chatbot.reranker is not None
        has_hyde = self.chatbot.hyde_llm is not None
        has_bm25 = self.chatbot.bm25_index is not None
        agentic_cfg = self.agentic_chatbot._agentic_cfg if has_agentic else None

        has_multi_corpus = (
            self.corpus_manager is not None
            and len(self.corpus_manager.corpus_names) >= 2
        )
        initial_title = (
            self.corpus_manager.default_corpus if has_multi_corpus else project
        )

        with gr.Blocks(title=f"{initial_title} Documentation Chatbot") as demo:
            with gr.Row():
                with gr.Column(scale=10):
                    header_md = gr.Markdown(f"# {initial_title} Documentation Chatbot")
                with gr.Column(scale=1, min_width=120):
                    theme_toggle = gr.Button("Switch theme", size="sm", elem_id="theme-toggle-btn")

            with gr.Row():
                with gr.Column(scale=1, min_width=240):
                    corpus_dropdown = None
                    if has_multi_corpus:
                        corpus_dropdown = gr.Dropdown(
                            choices=self.corpus_manager.corpus_names,
                            value=self.corpus_manager.default_corpus,
                            label="Corpus",
                            info="Switch documentation corpus (clears the current chat).",
                        )
                        gr.Markdown("---")

                    # ── Mode toggle (only shown when at least one agentic mode is available) ──
                    mode_choices = ["RAG"]
                    if has_agentic:
                        mode_choices.append("Agentic")
                    mode_radio = gr.Radio(
                        choices=mode_choices,
                        value="RAG",
                        label="Mode",
                        info="RAG: vector retrieval · Agentic: deepagents harness, "
                             "multi-hop page browsing",
                        visible=has_agentic,
                    )

                    # ── RAG params ────────────────────────────────────────────────
                    with gr.Column(visible=True) as rag_col:
                        gr.Markdown("### Filters")
                        module_filter = gr.Dropdown(
                            choices=["All"] + self.chatbot.available_modules,
                            value="All",
                            label="Module",
                            info="Restrict search to one module, or keep All to search across all.",
                        )
                        doc_type_filter = gr.Dropdown(
                            choices=["All", "Dev", "User", "Methodology"],
                            value="All",
                            label="Doc Type",
                            info="Dev = API reference & classes · User = tutorials & guides · Methodology = conceptual explanations & theory",
                        )

                        gr.Markdown("---")
                        gr.Markdown("### Retrieval")
                        search_depth = gr.Slider(
                            minimum=10,
                            maximum=max(80, cfg.k_standard, cfg.k_deep_dive),
                            value=k_default,
                            step=5,
                            label="Search depth (chunks)",
                            info=f"How many documentation chunks to retrieve before ranking. More = broader "
                                 f"context, slower. Defaults to k_standard ({cfg.k_standard}); switches to "
                                 f"k_deep_dive ({cfg.k_deep_dive}) when Deep Dive is enabled.",
                        )

                        deep_dive_notice = gr.Markdown(
                            "**Deep Dive is on** — it runs its own retrieve-and-summarize pipeline, so the "
                            "reranker, HyDE and BM25 options below do not apply and are hidden.",
                            visible=False,
                        )

                        # Grouped so Deep Dive can hide the whole lot at once — these stages
                        # are genuinely bypassed by the deep-dive chain.
                        with gr.Column(visible=True) as pipeline_col:
                            gr.Markdown("---")
                            gr.Markdown("### Hybrid search")
                            bm25_enabled = gr.Checkbox(
                                label="Enable BM25 hybrid retrieval",
                                value=has_bm25,
                                interactive=has_bm25,
                                info=(
                                    "Fuses a BM25 keyword search over the same corpus with the dense vector "
                                    "search using Reciprocal Rank Fusion. BM25 matches exact tokens, so it "
                                    "rescues precise symbol names (addFeature vs addNode) that embeddings "
                                    "blur together; the vector side still handles paraphrase. Costs no extra "
                                    "LLM call. Requires bm25_enabled: true in config.json."
                                    if has_bm25 else
                                    "Requires bm25_enabled: true in config.json and a non-empty ChromaDB "
                                    "(not available for this project)."
                                ),
                            )

                            gr.Markdown("---")
                            gr.Markdown("### Reranker")
                            reranker_enabled = gr.Checkbox(
                                label="Enable reranker",
                                value=has_reranker,
                                interactive=has_reranker,
                                info="Cross-encoder reranking. Requires the reranker model to be configured." if not has_reranker else "Cross-encoder reranking (BAAI/bge-reranker-v2-m3).",
                            )
                            with gr.Column(visible=has_reranker) as top_n_col:
                                top_n = gr.Slider(
                                    minimum=1,
                                    maximum=max(40, cfg.top_n_after_rerank),
                                    value=cfg.top_n_after_rerank,
                                    step=1,
                                    label="Top-N after rerank",
                                    info="Docs kept after cross-encoder reranking.",
                                )

                            gr.Markdown("---")
                            gr.Markdown("### HyDE")
                            hyde_enabled = gr.Checkbox(
                                label="Enable HyDE",
                                value=has_hyde,
                                interactive=has_hyde,
                                info=(
                                "Hypothetical Document Embeddings: before searching, an LLM writes a short "
                                "fake documentation passage answering your question, and that passage — not "
                                "your literal question — is embedded and used for the vector search. This "
                                "helps when your question is phrased very differently from how the docs word "
                                "things (paraphrase gap), since the fake passage is written in \"documentation "
                                "voice\" and embeds closer to real doc chunks. It costs one extra LLM call per "
                                "question and can hurt exact symbol/keyword lookups (BM25 and reranking still "
                                "use your real question, so those aren't affected). Requires hyde_enabled: true "
                                "in config.json."
                                    if has_hyde else
                                    "Requires hyde_enabled: true in config.json (not configured for this project)."
                                ),
                            )

                        gr.Markdown("---")
                        gr.Markdown("### Response")
                        style_choices = list(ChatbotConfig.RESPONSE_STYLES) + [ChatbotConfig.CONFIG_DEFAULT_STYLE]
                        style_info = " · ".join(
                            f"{name.split(' (')[0]}: temp={preset['temperature']}"
                            for name, preset in ChatbotConfig.RESPONSE_STYLES.items()
                        )
                        initial_style = next(
                            (
                                name
                                for name, preset in ChatbotConfig.RESPONSE_STYLES.items()
                                if preset["temperature"] == cfg.temperature
                            ),
                            ChatbotConfig.CONFIG_DEFAULT_STYLE,
                        )
                        response_style = gr.Dropdown(
                            choices=style_choices,
                            value=initial_style,
                            label="Style",
                            info=f"{style_info} · {ChatbotConfig.CONFIG_DEFAULT_STYLE}: "
                                 f"temp={cfg.temperature} (from config.json)",
                        )
                        deep_dive = gr.Checkbox(
                            label="Deep Dive mode",
                            value=False,
                            info="Multi-step analysis: summaries per batch then a final synthesis. Slower but "
                                 "more thorough. Uses its own retrieval path — reranker, HyDE and BM25 do not apply.",
                        )

                    # ── Agentic params ────────────────────────────────────────────
                    with gr.Column(visible=False) as agentic_col:
                        gr.Markdown("### Agentic params")
                        gr.Markdown(
                            "A deepagents agent decides for itself how many search/read "
                            "cycles to run, up to the step budget below."
                        )
                        max_chars_per_page = gr.Slider(
                            minimum=1000,
                            maximum=20000,
                            value=agentic_cfg.max_chars_per_page if agentic_cfg else 8000,
                            step=1000,
                            label="Max chars per page",
                            info="Characters read per HTML page. More = richer context, higher token cost.",
                        )
                        max_steps = gr.Slider(
                            minimum=1,
                            maximum=20,
                            value=agentic_cfg.max_steps if agentic_cfg else 6,
                            step=1,
                            label="Max steps",
                            info="Agent step budget — how many search/read cycles it may run "
                                 "before being forced to answer.",
                        )

                    # ── Shared ────────────────────────────────────────────────────
                    gr.Markdown("---")
                    answer_length = gr.Slider(
                        minimum=500,
                        maximum=max(4000, cfg.max_tokens),
                        value=cfg.max_tokens,
                        step=500,
                        label="Max answer length (tokens)",
                        info=f"Defaults to max_tokens ({cfg.max_tokens}) from config.json.",
                    )

                    save_defaults_btn = None
                    save_defaults_status = None
                    if self.on_save_defaults is not None:
                        gr.Markdown("---")
                        save_defaults_btn = gr.Button("Save as defaults", size="sm")
                        save_defaults_status = gr.Markdown("")

                with gr.Column(scale=3):
                    chat_display = gr.Chatbot(
                        height=800,
                        latex_delimiters=[
                            {"left": "$$", "right": "$$", "display": True},
                            {"left": "$", "right": "$", "display": False},
                            {"left": "\\[", "right": "\\]", "display": True},
                            {"left": "\\(", "right": "\\)", "display": False},
                        ],
                    )
                    additional_inputs = [
                        mode_radio,
                        module_filter,
                        doc_type_filter,
                        response_style,
                        deep_dive,
                        search_depth,
                        reranker_enabled,
                        top_n,
                        hyde_enabled,
                        bm25_enabled,
                        answer_length,
                        max_chars_per_page,
                        max_steps,
                    ]
                    if corpus_dropdown is not None:
                        additional_inputs.append(corpus_dropdown)

                    chatbot_interface = gr.ChatInterface(
                        fn=self._handle_message,
                        additional_inputs=additional_inputs,
                        examples=examples,
                        title=None,
                        description=None,
                        chatbot=chat_display,
                    )

            # ── Event handlers ────────────────────────────────────────────────────
            if corpus_dropdown is not None:
                def _on_corpus_change(selected_corpus):
                    new_bot, _ = self.corpus_manager.get(selected_corpus)
                    return (
                        gr.update(choices=["All"] + new_bot.available_modules, value="All"),
                        gr.update(value="All"),
                        gr.update(value=f"# {selected_corpus} Documentation Chatbot"),
                        [],
                    )

                corpus_dropdown.change(
                    fn=_on_corpus_change,
                    inputs=[corpus_dropdown],
                    outputs=[module_filter, doc_type_filter, header_md, chat_display],
                )
            if has_agentic:
                def _on_mode_change(mode):
                    return (
                        gr.update(visible=mode == "RAG"),
                        gr.update(visible=mode == "Agentic"),
                    )

                mode_radio.change(
                    fn=_on_mode_change,
                    inputs=[mode_radio],
                    outputs=[rag_col, agentic_col],
                )

            if has_reranker:
                reranker_enabled.change(
                    fn=lambda enabled: gr.update(visible=enabled),
                    inputs=[reranker_enabled],
                    outputs=[top_n_col],
                )

            # Deep Dive bypasses the rerank/HyDE/BM25 pipeline entirely, so hide those
            # controls rather than leaving them ticked and inert. Search depth also
            # follows k_deep_dive/k_standard, which is otherwise unreachable from the web UI.
            def _on_deep_dive_change(enabled):
                return (
                    gr.update(visible=not enabled),
                    gr.update(visible=enabled),
                    gr.update(value=cfg.k_deep_dive if enabled else cfg.k_standard),
                )

            deep_dive.change(
                fn=_on_deep_dive_change,
                inputs=[deep_dive],
                outputs=[pipeline_col, deep_dive_notice, search_depth],
            )

            if save_defaults_btn is not None and save_defaults_status is not None:
                save_defaults_btn.click(
                    fn=self._handle_save_defaults,
                    inputs=[
                        search_depth,
                        deep_dive,
                        bm25_enabled,
                        reranker_enabled,
                        top_n,
                        hyde_enabled,
                        response_style,
                        answer_length,
                        max_chars_per_page,
                        max_steps,
                    ],
                    outputs=[save_defaults_status],
                )

            js_toggle_light_dark = """
                () => {
                    const url = new URL(window.location);
                    const currentTheme = url.searchParams.get('__theme');
                    const newTheme = currentTheme === 'light' ? 'dark' : 'light';
                    url.searchParams.set('__theme', newTheme);
                    window.location.href = url.toString();
                }
                """

            # Theme toggle functionality
            theme_toggle.click(
                fn=None,
                inputs=None,
                outputs=theme_toggle,
                js=js_toggle_light_dark,
            )

        return demo

    def launch(self, share: bool = False, port: int = 7860, server_name: Optional[str] = None):
        """
        Launch web interface

        Args:
            share: Create public URL via Gradio
            port: Port number for web server
            server_name: Host interface to bind (defaults to GRADIO_SERVER_NAME or 127.0.0.1)
        """
        host = server_name or os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
        demo = self._build_gradio_interface()

        class BlackColor(gr.themes.Color):
            def __init__(self):
                # Define the color palette (50-950 brightness values)
                super().__init__(
                    c50="#000000",  # Lightest black
                    c100="#000000",
                    c200="#000000",
                    c300="#1a1a1a",
                    c400="#333333",
                    c500="#4d4d4d",  # Mid black
                    c600="#666666",
                    c700="#808080",
                    c800="#999999",
                    c900="#b3b3b3",
                    c950="#cccccc",  # Lightest variant
                )


        # Create theme with larger text - using Default which is explicitly light
        theme = gr.themes.Default(
            primary_hue="red",
            # neutral_hue="slate",
            text_size=gr.themes.Size(
                lg="22px",
                md="20px",
                sm="18px",
                xl="26px",
                xs="16px",
                xxl="30px",
                xxs="14px",
            ),
        )

        print("\n" + "=" * 70)
        print(f"Starting web interface on http://{host}:{port}")
        if self._docs_dirs:
            print("Serving local HTML docs for clickable source links:")
            for name, d in self._docs_dirs.items():
                print(f"  - {name}: {d} -> /local-docs/{quote(name, safe='')}/")
        print("=" * 70)

        if self._docs_dirs and not share:
            from fastapi import FastAPI
            from fastapi.staticfiles import StaticFiles
            import uvicorn

            app = FastAPI()
            for name, docs_dir in self._docs_dirs.items():
                mount_path = f"/local-docs/{quote(name, safe='')}"
                app.mount(
                    mount_path,
                    StaticFiles(directory=str(docs_dir), html=True),
                    name=f"local_docs_{name}",
                )
            gr.mount_gradio_app(app, demo, path="/", theme=theme)
            uvicorn.run(app, host=host, port=port)
        else:
            demo.launch(share=share, server_name=host, server_port=port, theme=theme)
