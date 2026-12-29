"""Structure-aware chunking for issue threads and release notes.

Each document is cleaned (HTML comments and empty issue-template sections removed), then split
along its own structure: Markdown sections first, then individual comments, paragraphs, lines
and, only as a last resort, words. Pieces are packed into chunks of at most CHUNK_TOKENS model
tokens with a CHUNK_OVERLAP_TOKENS tail carried over, and every chunk starts with a short header
(repo, document type, number, title) so it still makes sense when retrieved on its own.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from rag.config import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS, MAX_CHUNKS_PER_DOC

TokenCounter = Callable[[str], int]

# Stored with every synced document: changing the chunking rules or sizes changes this string,
# and the vector sync then re-embeds every document. Bump the "v" when the logic changes.
CHUNKER_VERSION = f"chunker-v2/{CHUNK_TOKENS}t/{CHUNK_OVERLAP_TOKENS}o/{MAX_CHUNKS_PER_DOC}max"

# Split points from coarse to fine. Each one is kept at the start of the piece that follows it,
# so a heading or a "**@user** (date):" comment line stays attached to its own text.
SEPARATORS = ("\n## ", "\n### ", "\n**@", "\n\n", "\n")

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# An issue-template heading whose answer is "_No response_" (GitHub's empty form field).
_EMPTY_TEMPLATE_SECTION = re.compile(r"^#{2,4} [^\n]*\n+_No response_\s*$", re.MULTILINE)
_MANY_BLANK_LINES = re.compile(r"\n{3,}")
# Control characters (NUL included, which Postgres text cannot store); keeps \t and \n.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MAX_TITLE_CHARS = 200


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str  # header + body: this exact text is embedded and keyword-indexed
    token_count: int


def whitespace_token_count(text: str) -> int:
    """Rough stand-in for a real tokenizer (tests, dry runs)."""
    return len(text.split())


def strip_control_chars(text: str) -> str:
    return _CONTROL_CHARS.sub("", text)


def clean_text(text: str) -> str:
    text = strip_control_chars(text.replace("\r\n", "\n"))
    text = _HTML_COMMENT.sub("", text)
    text = _EMPTY_TEMPLATE_SECTION.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return _MANY_BLANK_LINES.sub("\n\n", text).strip()


def build_header(doc: Mapping[str, Any]) -> str:
    title = " ".join(strip_control_chars(doc.get("title") or "").split())[:_MAX_TITLE_CHARS]
    if doc.get("doc_type") == "issue_thread" and doc.get("issue_number") is not None:
        kind = f"Issue #{doc['issue_number']}"
    elif doc.get("doc_type") == "release_note":
        kind = "Release"
    else:
        kind = str(doc.get("doc_type") or "Document")
    header = f"[{doc.get('repo_name', '')}] {kind}"
    return f"{header}: {title}" if title else header


def _split_keeping_separator(text: str, sep: str) -> list[str]:
    parts = text.split(sep)
    return [parts[0], *(sep.lstrip("\n") + part for part in parts[1:])]


def _split_long_word(word: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Cut one huge "word" (minified JSON, a base64 blob) into slices of at most max_tokens."""
    pieces: list[str] = []
    start = 0
    while start < len(word):
        rest = word[start:]
        size = max(1, len(rest) * max_tokens // max(count(rest), 1))
        while size > 1 and count(rest[:size]) > max_tokens:
            size = size * 3 // 4
        pieces.append(rest[:size])
        start += size
    return pieces


def _split_words(text: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Last resort for one giant line (pasted logs): fixed windows of words."""
    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for word in text.split():
        word_tokens = max(count(word), 1)
        if word_tokens > max_tokens:
            if current:
                pieces.append(" ".join(current))
                current, current_tokens = [], 0
            pieces.extend(_split_long_word(word, max_tokens, count))
            continue
        if current and current_tokens + word_tokens > max_tokens:
            pieces.append(" ".join(current))
            current, current_tokens = [], 0
        current.append(word)
        current_tokens += word_tokens
    if current:
        pieces.append(" ".join(current))
    return pieces


def split_text(
    text: str, max_tokens: int, count: TokenCounter, separators: tuple[str, ...] = SEPARATORS
) -> list[str]:
    """Split text into pieces of at most max_tokens, using the coarsest separator that works."""
    text = text.strip()
    if not text:
        return []
    if count(text) <= max_tokens:
        return [text]
    for i, sep in enumerate(separators):
        if sep in text:
            pieces: list[str] = []
            for part in _split_keeping_separator(text, sep):
                pieces.extend(split_text(part, max_tokens, count, separators[i + 1 :]))
            return pieces
    return _split_words(text, max_tokens, count)


def _overlap_tail(text: str, overlap_tokens: int, count: TokenCounter) -> str:
    """The last ~overlap_tokens of a chunk, cut on a word boundary."""
    if overlap_tokens <= 0:
        return ""
    words = text.split()
    k = min(len(words), overlap_tokens)
    while k > 0 and count(" ".join(words[-k:])) > overlap_tokens:
        k -= max(1, k // 8)
    return " ".join(words[-k:]) if k > 0 else ""


def chunk_document(
    doc: Mapping[str, Any],
    count: TokenCounter = whitespace_token_count,
    chunk_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    max_chunks: int = MAX_CHUNKS_PER_DOC,
) -> list[Chunk]:
    """Turn one mart_rag_documents row into header-prefixed, overlapping chunks."""
    header = build_header(doc)
    body = clean_text(doc.get("content_text") or "")
    header_tokens = count(header) + 1  # +1 for the line break
    body_budget = chunk_tokens - header_tokens
    if body_budget <= overlap_tokens:
        raise ValueError(f"chunk_tokens={chunk_tokens} leaves no room for the body of {doc}")

    pieces = split_text(body, body_budget - overlap_tokens, count)
    bodies: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for piece in pieces:
        piece_tokens = count(piece)
        if current and current_tokens + piece_tokens > body_budget:
            finished = "\n\n".join(current)
            bodies.append(finished)
            if len(bodies) >= max_chunks:
                break
            tail = _overlap_tail(finished, overlap_tokens, count)
            current = [tail] if tail else []
            current_tokens = count(tail) if tail else 0
        current.append(piece)
        current_tokens += piece_tokens
    else:
        if current:
            bodies.append("\n\n".join(current))

    if not bodies:  # title only (e.g. an issue with an empty body)
        bodies = [""]
    chunks = []
    for index, chunk_body in enumerate(bodies[:max_chunks]):
        content = f"{header}\n{chunk_body}".strip()
        chunks.append(
            Chunk(
                chunk_id=f"{doc['doc_id']}#{index}",
                doc_id=doc["doc_id"],
                chunk_index=index,
                content=content,
                token_count=count(content),
            )
        )
    return chunks
