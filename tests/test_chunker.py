from rag.chunker import (
    build_header,
    chunk_document,
    clean_text,
    split_text,
    whitespace_token_count,
)


def make_doc(content: str, **overrides) -> dict:
    doc = {
        "doc_id": "issue:fastapi/fastapi#42",
        "repo_name": "fastapi/fastapi",
        "doc_type": "issue_thread",
        "issue_number": 42,
        "title": "Streaming response hangs",
        "content_text": content,
        "content_hash": "h1",
    }
    doc.update(overrides)
    return doc


def words(n: int, word: str = "token") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


def test_clean_text_drops_template_noise():
    raw = (
        "### What happened?\r\n\r\nIt crashed.<!-- please fill this in -->\n\n\n\n"
        "### Operating System\n\n_No response_\n\n### Versions\n\n0.115"
    )
    assert clean_text(raw) == "### What happened?\n\nIt crashed.\n\n### Versions\n\n0.115"


def test_control_characters_are_removed():
    # A real issue in the data contained a NUL byte, which Postgres text columns reject.
    doc = make_doc("panic at\x00 offset 0x1f\x1b[31m\tred", title="Crash\x00 on start")
    chunk = chunk_document(doc)[0]
    assert "\x00" not in chunk.content and "\x1b" not in chunk.content
    assert (
        chunk.content
        == "[fastapi/fastapi] Issue #42: Crash on start\npanic at offset 0x1f[31m\tred"
    )


def test_header_names_repo_kind_and_title():
    assert build_header(make_doc("x")) == "[fastapi/fastapi] Issue #42: Streaming response hangs"
    release = make_doc("x", doc_type="release_note", issue_number=None, title="v1.2.0")
    assert build_header(release) == "[fastapi/fastapi] Release: v1.2.0"


def test_short_document_is_one_chunk_with_header():
    chunks = chunk_document(make_doc("It hangs after the first byte."))
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "issue:fastapi/fastapi#42#0"
    assert chunks[0].content.startswith("[fastapi/fastapi] Issue #42: Streaming response hangs\n")
    assert chunks[0].content.endswith("It hangs after the first byte.")


def test_empty_body_still_gives_a_title_chunk():
    chunks = chunk_document(make_doc(""))
    assert [c.content for c in chunks] == ["[fastapi/fastapi] Issue #42: Streaming response hangs"]


def test_chunks_respect_the_token_budget_and_overlap():
    content = "\n\n".join(words(30, f"p{i}w") for i in range(20))  # 600 words
    chunks = chunk_document(make_doc(content), chunk_tokens=100, overlap_tokens=10)
    assert len(chunks) > 5
    assert all(c.token_count <= 100 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for previous, current in zip(chunks, chunks[1:], strict=False):
        tail = previous.content.split()[-10:]
        body = current.content.split("\n", 1)[1]
        assert body.split()[:10] == tail  # each chunk starts with the previous chunk's tail


def test_every_word_is_kept():
    content = "\n\n".join(words(30, f"p{i}w") for i in range(20))
    chunks = chunk_document(make_doc(content), chunk_tokens=100, overlap_tokens=0)
    kept = [w for c in chunks for w in c.content.split("\n", 1)[1].split()]
    assert kept == content.split()


def test_comments_are_split_on_their_own_boundaries():
    comment_list = [f"**@user{i}** (2025-01-06):\n{words(40, f'c{i}w')}" for i in range(4)]
    content = "Body text.\n\n## Comments\n\n" + "\n\n".join(comment_list)
    chunks = chunk_document(make_doc(content), chunk_tokens=60, overlap_tokens=0)
    # Two 42-word comments do not fit in one 53-token body, so each comment sits whole in
    # its own chunk, author line included, instead of being cut in the middle.
    assert len(chunks) == 4
    for comment, chunk in zip(comment_list, chunks, strict=True):
        assert chunk.content.endswith(comment)


def test_one_giant_line_falls_back_to_word_windows():
    pieces = split_text(words(250), max_tokens=100, count=whitespace_token_count)
    assert [whitespace_token_count(p) for p in pieces] == [100, 100, 50]


def test_a_word_longer_than_the_budget_is_cut_by_characters():
    # Real case: minified JSON pasted into an issue, one "word" of 600+ model tokens.
    def char_count(text: str) -> int:  # 1 token per 4 characters, like a subword tokenizer
        return -(-len(text) // 4)

    blob = '{"nodes":[' + ",".join(f'{{"id":{i},"op":"conv"}}' for i in range(200)) + "]}"
    pieces = split_text(f"before {blob} after", max_tokens=100, count=char_count)
    assert all(char_count(p) <= 100 for p in pieces)
    assert pieces[0] == "before" and pieces[-1] == "after"
    assert "".join(pieces[1:-1]) == blob  # nothing lost, nothing duplicated


def test_huge_documents_are_capped():
    content = "\n\n".join(words(50) for _ in range(200))
    chunks = chunk_document(make_doc(content), chunk_tokens=100, overlap_tokens=10, max_chunks=5)
    assert len(chunks) == 5
