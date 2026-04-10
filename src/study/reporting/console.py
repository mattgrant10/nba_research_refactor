"""Console-first display helpers and step formatting."""

from __future__ import annotations

import os
import sys
from typing import Iterable

from study.config import DEFAULT_CONSOLE_WIDTH


_RESET = "\033[0m"
_STYLES = {
    "banner": "\033[1;96m",
    "section": "\033[1;94m",
    "step": "\033[1;95m",
    "success": "\033[1;92m",
    "warning": "\033[1;93m",
    "danger": "\033[1;91m",
    "muted": "\033[90m",
    "accent": "\033[1;36m",
}


def _supports_color() -> bool:
    return sys.stdout.isatty() and os.getenv("NO_COLOR") is None


def style_text(text: object, style: str | None = None) -> str:
    """Apply ANSI styling when the terminal supports color."""
    plain = str(text)
    if not style or not _supports_color():
        return plain
    prefix = _STYLES.get(style)
    if not prefix:
        return plain
    return f"{prefix}{plain}{_RESET}"


def _rule(char: str = "=", width: int = DEFAULT_CONSOLE_WIDTH) -> str:
    return char * width


def print_banner(title: str, subtitle: str | None = None, width: int = DEFAULT_CONSOLE_WIDTH) -> None:
    """Print the top-level run banner."""
    print()
    print(style_text(_rule("█", width), "banner"))
    print(style_text(_rule("█", width), "banner"))
    print(style_text(f"{title:^{width}}", "banner"))
    if subtitle:
        print(style_text(f"{subtitle:^{width}}", "accent"))
    print(style_text(_rule("█", width), "banner"))
    print(style_text(_rule("█", width), "banner"))
    print()


def print_section(title: str, width: int = DEFAULT_CONSOLE_WIDTH, char: str = "=") -> None:
    """Print a plain section heading."""
    print()
    print(style_text(_rule(char, width), "section"))
    print(style_text(title, "section"))
    print(style_text(_rule(char, width), "section"))


def print_step_header(
    step_name: str,
    step_number: int | None = None,
    total_steps: int | None = None,
    width: int = DEFAULT_CONSOLE_WIDTH,
) -> None:
    """Print a study step header."""
    label = step_name.upper()
    if step_number is not None and total_steps is not None:
        label = f"STEP {step_number}/{total_steps}: {label}"
    elif step_number is not None:
        label = f"STEP {step_number}: {label}"
    print()
    print(style_text(_rule("═", width), "step"))
    print(style_text(label, "step"))
    print(style_text(_rule("═", width), "step"))


def print_step_footer(
    step_name: str,
    width: int = DEFAULT_CONSOLE_WIDTH,
    status: str = "COMPLETE",
) -> None:
    """Print a short footer at the end of a step."""
    print()
    footer_style = "success" if status.upper() == "COMPLETE" else "warning"
    print(style_text(_rule("─", width), footer_style))
    print(style_text(f"{step_name}: {status}", footer_style))
    print(style_text(_rule("─", width), footer_style))


def print_warning_block(
    messages: Iterable[str],
    title: str = "WARNING",
    width: int = DEFAULT_CONSOLE_WIDTH,
) -> None:
    """Print a warning block separated from the main flow."""
    print()
    print(style_text(_rule("!", width), "danger"))
    print(style_text(title, "danger"))
    print(style_text(_rule("!", width), "danger"))
    for message in messages:
        print(style_text(f"- {message}", "warning"))
    print(style_text(_rule("!", width), "danger"))


def print_kv_block(title: str, rows: Iterable[tuple[str, object]], width: int = DEFAULT_CONSOLE_WIDTH) -> None:
    """Print a compact key-value summary block."""
    print()
    print(style_text(_rule("─", width), "accent"))
    print(style_text(title, "accent"))
    print(style_text(_rule("─", width), "accent"))
    for key, value in rows:
        print(f"{style_text(key, 'accent')}: {style_text(value, 'muted')}")
