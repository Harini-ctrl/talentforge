"""Repair and normalise text extracted from PDFs."""

from __future__ import annotations

import re
import unicodedata

import ftfy

_BROKEN_DASH = re.compile("\u00ef\u00bc[\u200b\u008d]?")  # a full-width dash ftfy cannot repair
_DASHES = re.compile("[\u2010-\u2015\u2212]")
_BULLETS = re.compile("[\u2022\u25cf\u25aa\u25a0\u25e6]")
_LEADING_HASHES = re.compile(r"(?m)^[ \t]*#+[ \t]*")


def clean_text(text: str) -> str:
    """Repair mojibake, reduce to ASCII and tidy whitespace.

    Dashes become '-' (date ranges need them) and leading '#' marks are dropped, because the chunker
    uses markdown headings to mark sections. A '#' inside a word, as in C#, is kept.
    """
    text = ftfy.fix_text(text).replace("\x0c", "\n")
    text = _BROKEN_DASH.sub(" - ", text)
    text = text.replace("\u200b", "").replace("\u00a0", " ")
    text = _DASHES.sub("-", text)
    text = _BULLETS.sub("-", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.replace("**", "")
    text = _LEADING_HASHES.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
