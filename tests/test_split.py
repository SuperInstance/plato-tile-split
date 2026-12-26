"""Tests for the tile splitter.

Every case is deterministic: no network, no clock, no randomness.
"""
import pytest

from plato_tile_split import SubTile, TileSplitter


@pytest.fixture
def splitter():
    return TileSplitter(min_chunk_size=10, max_chunk_size=100)


# ─── by_sentence ────────────────────────────────────────────


def test_by_sentence_splits_on_terminators(splitter):
    tiles = splitter.by_sentence("One two three. Four five six.")
    assert len(tiles) == 2
    assert tiles[0].content == "One two three."
    assert tiles[1].content == "Four five six."
    assert all(t.tags == ["sentence-split"] for t in tiles)


def test_by_sentence_indices_are_contiguous(splitter):
    tiles = splitter.by_sentence("One two three. Four five six.")
    assert [t.index for t in tiles] == [0, 1]


def test_by_sentence_groups_until_the_minimum_is_reached():
    splitter = TileSplitter(min_chunk_size=100, max_chunk_size=1000)
    tiles = splitter.by_sentence("One two three. Four five six.")
    # Both sentences are shorter than the minimum, so they are grouped into
    # one chunk rather than dropped.
    assert len(tiles) == 1
    assert tiles[0].content == "One two three. Four five six."


def test_by_sentence_loses_no_content(splitter):
    text = "Alpha bravo charlie. Delta echo foxtrot. Golf hotel india."
    tiles = splitter.by_sentence(text)
    assert " ".join(t.content for t in tiles) == text


def test_by_sentence_handles_question_and_bang(splitter):
    tiles = splitter.by_sentence("Is it here? Yes it is! Certainly.")
    assert len(tiles) == 3


def test_by_sentence_of_empty_content(splitter):
    assert splitter.by_sentence("") == []


# ─── by_paragraph ───────────────────────────────────────────


def test_by_paragraph_keeps_the_leading_short_paragraph(splitter):
    tiles = splitter.by_paragraph("Tiny.\n\n" + "x" * 60)
    assert len(tiles) == 2
    assert tiles[0].content == "Tiny."
    assert tiles[1].content == "x" * 60


def test_by_paragraph_indices_have_no_gaps(splitter):
    # The third paragraph is too short and is dropped. The three that remain
    # must still be numbered 0, 1 and 2, not 0, 1 and 3.
    tiles = splitter.by_paragraph(
        "Tiny.\n\n" + "x" * 60 + "\n\nTiny.\n\n" + "y" * 60
    )
    assert len(tiles) == 3
    assert [t.index for t in tiles] == [0, 1, 2]


def test_by_paragraph_ignores_empty_paragraphs(splitter):
    tiles = splitter.by_paragraph("First one.\n\n\n\nSecond one.")
    assert len(tiles) == 2
    assert [t.index for t in tiles] == [0, 1]


def test_by_paragraph_of_empty_content(splitter):
    assert splitter.by_paragraph("") == []


# ─── by_word ────────────────────────────────────────────────


def test_by_word_splits_on_the_word_count(splitter):
    tiles = splitter.by_word("a b c d e", words=2)
    assert [t.content for t in tiles] == ["a b", "c d", "e"]
    assert [t.index for t in tiles] == [0, 1, 2]


def test_by_word_loses_no_words(splitter):
    text = "one two three four five six seven"
    tiles = splitter.by_word(text, words=3)
    assert " ".join(t.content for t in tiles) == text


def test_by_word_defaults_to_the_max_chunk_size(splitter):
    tiles = splitter.by_word("a b c")
    assert len(tiles) == 1


def test_by_word_rejects_a_negative_count(splitter):
    with pytest.raises(ValueError):
        splitter.by_word("a b c", words=-1)


def test_by_word_of_empty_content(splitter):
    assert splitter.by_word("") == []


# ─── by_size ────────────────────────────────────────────────


def test_by_size_splits_on_the_character_count(splitter):
    tiles = splitter.by_size("abcdefghij", size=3)
    assert [t.content for t in tiles] == ["abc", "def", "ghi", "j"]
    assert [t.index for t in tiles] == [0, 1, 2, 3]


def test_by_size_loses_no_characters(splitter):
    text = "abcdefghijklmnop"
    tiles = splitter.by_size(text, size=4)
    assert "".join(t.content for t in tiles) == text


def test_by_size_indices_have_no_gaps(splitter):
    # The first slice is whitespace only and is dropped. The remaining slice
    # must still be numbered 0.
    tiles = splitter.by_size("     x", size=3)
    assert len(tiles) == 1
    assert tiles[0].index == 0


def test_by_size_defaults_to_the_max_chunk_size(splitter):
    tiles = splitter.by_size("abcdefghij", size=0)
    assert len(tiles) == 1


def test_by_size_rejects_a_negative_size(splitter):
    with pytest.raises(ValueError):
        splitter.by_size("abcdefghij", size=-1)


def test_by_size_of_empty_content(splitter):
    assert splitter.by_size("") == []


# ─── by_markdown ────────────────────────────────────────────


def test_by_markdown_splits_on_a_heading(splitter):
    tiles = splitter.by_markdown("# Title\n\nBody one.\n\n## Sub\n\nBody two.")
    assert len(tiles) == 2
    assert tiles[0].content.startswith("# Title")
    assert tiles[1].content.startswith("## Sub")
    assert [t.index for t in tiles] == [0, 1]


def test_by_markdown_splits_on_a_deep_heading(splitter):
    tiles = splitter.by_markdown("###### Deep\n\nBody.")
    assert len(tiles) == 1
    assert tiles[0].content.startswith("###### Deep")


def test_by_markdown_ignores_a_hash_without_a_space(splitter):
    tiles = splitter.by_markdown("#NotAHeading\nBody.")
    assert len(tiles) == 1


def test_by_markdown_ignores_a_hash_inside_a_line(splitter):
    tiles = splitter.by_markdown("Some text # not a heading\nBody.")
    assert len(tiles) == 1


def test_by_markdown_of_empty_content(splitter):
    assert splitter.by_markdown("") == []


# ─── by_code_block ──────────────────────────────────────────


def test_by_code_block_separates_prose_from_code(splitter):
    content = "Prose before.\n\n```python\nprint(1)\n```\n\nProse after."
    tiles = splitter.by_code_block(content)
    assert [t.tags[0] for t in tiles] == ["prose", "code-block", "prose"]
    assert [t.index for t in tiles] == [0, 1, 2]


def test_by_code_block_finds_a_fence_without_a_language(splitter):
    tiles = splitter.by_code_block("```\nplain code\n```")
    assert len(tiles) == 1
    assert tiles[0].tags == ["code-block"]


def test_by_code_block_finds_a_fence_in_a_crlf_file(splitter):
    tiles = splitter.by_code_block("```python\r\nprint(1)\r\n```")
    assert len(tiles) == 1
    assert tiles[0].tags == ["code-block"]


def test_by_code_block_indices_have_no_gaps(splitter):
    # The whitespace between the two blocks is not a tile. The two that
    # remain must be numbered 0 and 1, not 1 and 3.
    tiles = splitter.by_code_block(
        "```\ncode one\n```\n\n   \n\n```\ncode two\n```"
    )
    assert len(tiles) == 2
    assert [t.index for t in tiles] == [0, 1]


def test_by_code_block_of_empty_content(splitter):
    assert splitter.by_code_block("") == []


# ─── auto ───────────────────────────────────────────────────


def test_auto_picks_the_markdown_strategy(splitter):
    tiles = splitter.auto("# Title\n\nBody one.\n\n## Sub\n\nBody two.")
    assert all(t.tags == ["markdown-split"] for t in tiles)


def test_auto_keeps_a_short_document_atomic(splitter):
    tiles = splitter.auto("A short document.")
    assert len(tiles) == 1
    assert tiles[0].tags == ["atomic"]
    assert tiles[0].index == 0


def test_auto_falls_back_to_size_for_a_long_document():
    splitter = TileSplitter(min_chunk_size=10, max_chunk_size=20)
    tiles = splitter.auto("x" * 100)
    assert all(t.tags == ["size-split"] for t in tiles)
    assert [t.index for t in tiles] == list(range(len(tiles)))


def test_auto_picks_the_code_strategy_for_a_long_document_with_code():
    splitter = TileSplitter(min_chunk_size=10, max_chunk_size=20)
    content = "Prose.\n\n```python\n" + "print(1)\n" * 20 + "```"
    tiles = splitter.auto(content)
    assert "code-block" in [t.tags[0] for t in tiles]


def test_auto_of_empty_content(splitter):
    assert splitter.auto("") == []


# ─── estimate_chunks ────────────────────────────────────────


def test_estimate_chunks_ignores_empty_paragraphs(splitter):
    assert splitter.estimate_chunks("one\n\n\n\ntwo", "paragraph") == 2


def test_estimate_chunks_is_never_below_one(splitter):
    assert splitter.estimate_chunks("", "paragraph") == 1
    assert splitter.estimate_chunks("", "sentence") == 1
    assert splitter.estimate_chunks("", "word") == 1
    assert splitter.estimate_chunks("", "auto") == 1


def test_estimate_chunks_for_every_strategy(splitter):
    text = "One. Two.\n\nA paragraph.\n\nAnother one here."
    for strategy in ("sentence", "paragraph", "word", "auto"):
        assert splitter.estimate_chunks(text, strategy) >= 1


# ─── surface ────────────────────────────────────────────────


def test_subtile_defaults():
    tile = SubTile(content="c", parent_id="p", index=0)
    assert tile.confidence == 1.0
    assert tile.tags == []
    assert tile.metadata == {}


def test_stats_lists_the_strategies(splitter):
    stats = splitter.stats
    assert stats["min_chunk"] == 10
    assert stats["max_chunk"] == 100
    assert "auto" in stats["strategies"]


def test_parent_id_is_passed_through(splitter):
    tiles = splitter.by_sentence("One two three. Four five six.", parent_id="tile-7")
    assert all(t.parent_id == "tile-7" for t in tiles)
