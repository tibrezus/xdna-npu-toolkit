"""The one colour vocabulary for both CLIs (#98).

Two private `_c` helpers used to live side by side with OPPOSITE parameter
orders (`engine/cli.py` took `(code, text)`, `xdna_npu/cli.py` took
`(text, color)`); both parameters were `str`, so a swapped call site
type-checked and rendered garbage with no test failing. One module, one
order: `(text, code)` -- text first, because that is how the call reads in
the surrounding f-string (`{_c("none found", RED)}` puts the payload where
the reader's eye already is, exactly like `{node}` next to it). The escape
bytes exist only here; the CLIs import the constants and alias `c` as `_c`
for call-site readability.

TTY gate preserved verbatim from both predecessors: colour only when
`sys.stdout.isatty()`. There is deliberately no NO_COLOR / TERM=dumb
handling -- that capability never existed, and unifying the vocabulary is
not the same as making output non-tty-safe (a follow-up would need its own
issue).
"""
from __future__ import annotations

import sys

GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
CYAN = "\033[36m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def use_color() -> bool:
    """Colour only for a real terminal, as in both predecessor helpers."""
    return sys.stdout.isatty()


def c(text: str, code: str) -> str:
    """Wrap `text` in ANSI `code` (+ RESET) when stdout is a TTY, else plain."""
    return f"{code}{text}{RESET}" if use_color() else text
