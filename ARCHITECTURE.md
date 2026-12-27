# Architecture: plato-tile-split

The Rust crate (`src/lib.rs`) is a single module. The Python package in
`src/plato_tile_split/` is a separate, independent splitter and is not
described here.

## Data flow

```
&str ──► fenced_blocks()            byte ranges of ``` blocks (if code_aware)
     ──► split_range(from, to)      loop: room = [start, start + limit]
            └─► cut(done, limit)     rank candidate cut points in the
                                     second half of the room; keep a
                                     fitting fenced block whole
     ──► Vec<Chunk>                 owned copies of input slices + byte offsets
```

`split_n` picks `n` roughly equal targets (pulled back to the last `. `)
and runs `split_range` only on parts that exceed the limit.
`split_by` runs `split_range` on each delimiter-separated part.
`split_code` first cuts at depth-0 newlines and closing braces (a small
lexer skips strings and comments), joins short pieces, then runs
`split_range` with no fenced blocks.

## Cut ranking

Candidates are UTF-8 boundaries in the second half of the available
room. Rank, highest first: +6 if outside every fenced block; then 5
before a `#` line, 4 after a blank line, 3 after a newline, 2 after
`. `/`! `/`? `, 1 after a space, 0 anywhere. The latest position wins
ties. A fenced block is therefore split only when it is longer than the
limit by itself.

## Invariants (pinned in `src/lib.rs` property tests and
`tests/textbook_invariants.rs`)

- Every chunk equals `input[start_char..end_char]` (byte offsets).
- Every chunk is at most `max(4, floor(max_tokens · chars_per_token))`
  bytes.
- Chunks are in order and cover the input; with no overlap they
  concatenate to the input exactly.

## Non-goals

- No tokenizer: token counts are `ceil(bytes / chars_per_token)`. For
  exact counts, tokenize the chunks with the tokenizer of the target
  model.
- No Markdown or language parser: chunk types and code splitting are
  heuristics.
- No performance claims are made; no benchmark exists in this
  repository.
