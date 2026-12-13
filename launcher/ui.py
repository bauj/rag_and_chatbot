"""
ANSI styling, ASCII banner, and flow-control helpers for the launch.py CLI.

Pure standard library with automatic graceful fallback when stdout is not a
TTY, ``NO_COLOR`` is set, or ``TERM=dumb``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import List, Optional, TextIO

from .profile import LauncherProfile, effective_llm

RAGLIB_LOGO = "\n".join(
    [
        r"  ___    _   ___ _    ___ ___ ",
        r" | _ \  /_\ / __| |  |_ _| _ )",
        " |   / / _ \\ (_ | |__ | || _ \\",
        r" |_|_\/_/ \_\___|____|___|___/",
    ]
)

BACK_TOKENS = frozenset({":b", ":back", ":c", ":cancel"})
MENU_BACK_TOKENS = frozenset({"b", "back", "c", "cancel", ":b", ":back", ":c", ":cancel"})


class FlowCancelled(Exception):
    """Raised when the user backs out of or cancels an interactive sub-flow."""


def should_use_color(stream: Optional[TextIO] = None) -> bool:
    """Return True if ANSI color output is appropriate for *stream*."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    target = stream if stream is not None else sys.stdout
    try:
        return bool(target.isatty())
    except Exception:
        return False


def _supports_unicode(stream: Optional[TextIO] = None) -> bool:
    target = stream if stream is not None else sys.stdout
    enc = getattr(target, "encoding", None) or ""
    return "utf" in enc.lower()


class Theme:
    """Lightweight ANSI text formatter with graceful plain-text fallback."""

    _RESET = "\033[0m"
    _BOLD = "\033[1m"
    _DIM = "\033[2m"
    _CYAN = "\033[36m"
    _GREEN = "\033[32m"
    _YELLOW = "\033[33m"
    _RED = "\033[31m"

    def __init__(self, use_color: Optional[bool] = None, *, stream: Optional[TextIO] = None) -> None:
        self._stream = stream
        self.use_color = should_use_color(stream) if use_color is None else bool(use_color)
        self._rule_char = "─" if _supports_unicode(stream) else "-"

    def _wrap(self, code: str, text: str) -> str:
        if not self.use_color:
            return text
        return f"{code}{text}{self._RESET}"

    def bold(self, text: str) -> str:
        return self._wrap(self._BOLD, text)

    def dim(self, text: str) -> str:
        return self._wrap(self._DIM, text)

    def accent(self, text: str) -> str:
        return self._wrap(self._CYAN, text)

    def ok(self, text: str) -> str:
        return self._wrap(self._GREEN, text)

    def warn(self, text: str) -> str:
        return self._wrap(self._YELLOW, text)

    def err(self, text: str) -> str:
        return self._wrap(self._RED, text)

    def key(self, label: str) -> str:
        if not self.use_color:
            return f"[{label}]"
        return f"{self._BOLD}{self._CYAN}[{label}]{self._RESET}"

    def badge(self, label: str, *, style: str = "dim") -> str:
        raw = f"[{label}]"
        fn = {
            "ok": self.ok,
            "warn": self.warn,
            "err": self.err,
            "accent": self.accent,
            "dim": self.dim,
        }.get(style, self.dim)
        return fn(raw)

    def divider(self, width: int = 62) -> str:
        return self.dim(self._rule_char * width)

    def banner(self) -> str:
        logo = self._wrap(f"{self._BOLD}{self._CYAN}", RAGLIB_LOGO)
        subtitle = self.dim("  Documentation RAG Launcher")
        return f"\n{logo}\n{subtitle}"

    def section(self, title: str, *, hint: str = "Ctrl+C or :b to go back") -> str:
        header = self.bold(self.accent(f"  {title}"))
        suffix = f"  {self.dim(f'({hint})')}" if hint else ""
        return f"\n{self.divider()}\n{header}{suffix}\n{self.divider()}"

    def format_status_lines(
        self,
        profile: LauncherProfile,
        hf_home: Path,
        dbs_hint: Optional[str] = None,
    ) -> List[str]:
        llm = effective_llm(profile)
        if llm.model and llm.base_url:
            llm_str = f"{llm.model} @ {llm.base_url}"
        elif llm.model or llm.base_url:
            llm_str = llm.model or llm.base_url
        else:
            llm_str = "(not configured)"

        if profile.reranker.enabled:
            rer_str = self.ok("on") + self.dim(f" ({profile.reranker.type})")
        else:
            rer_str = self.dim("off")

        dbs_str = dbs_hint or "(not set)"
        line1 = f"  {self.dim('LLM:')} {llm_str}   {self.dim('Reranker:')} {rer_str}"
        line2 = f"  {self.dim('HF_HOME:')} {hf_home}   {self.dim('DBs:')} {dbs_str}"
        return [line1, line2]
