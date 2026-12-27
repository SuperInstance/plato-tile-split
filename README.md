# plato-tile-split

A text chunker with a hard byte limit: it cuts a `&str` into consecutive
exact slices of at most `max(4, ⌊max_tokens · chars_per_token⌋)` bytes,
preferring heading, paragraph, line, sentence, and word boundaries,
keeping a fenced code block whole when it fits, with optional overlap
and a brace-depth mode for source code.

```toml
[dependencies]
plato-tile-split = "0.2.1"
```

This repository also holds a separate Python splitter
(`pip install plato-tile-split`, in `src/plato_tile_split/`). This
README describes the Rust crate only.

## Why it exists

How do you cut a document into pieces that each fit a context budget,
lose nothing, and break at the most natural place available? The crate
answers with a deterministic greedy rule and three invariants a caller
can rely on: every chunk is an exact slice of the input, every chunk is
within the byte limit, and the chunks cover the input in order (joining
back into it exactly when there is no overlap).

Negative space:

- **No tokenizer.** Token counts are `⌈bytes / chars_per_token⌉`. For an
  exact budget, tokenize the chunks with the target model's tokenizer
  and lower `max_tokens` if needed.
- **No semantic or embedding-based splitting.** Boundaries are found by
  byte patterns, not meaning.
- **No Markdown or programming-language parser.** `ChunkType` labels
  and `split_code` are heuristics (see *Theory*).
- **Not streaming.** The whole input is in memory; chunks are owned
  `String` copies.

## Theory

**Definitions.** Input `T` of `|T|` bytes. Byte limit
`L = max(4, ⌊max_tokens · c⌋)`, where `c = chars_per_token` if it is
positive and finite, else 4.0. Overlap `V = min(⌊overlap_tokens · c⌋, ⌊L/2⌋)`.
A *chunk* is `(start, end)` with `T[start..end]` its text; offsets are
byte offsets on UTF-8 character boundaries (the fields are called
`start_char`/`end_char`, but they count bytes).

**The greedy rule (`split`).** Keep `done` = end of the previous chunk
and `start` = start of the current one. The room is
`[start, floor_boundary(start + L)]`. If the rest of the input fits, the
chunk ends at `|T|`. Otherwise the cut is chosen among character
boundaries in the second half of `(done, limit]`, maximising the rank

| rank | position |
|---|---|
| +6 | not inside a fenced (three-backtick) block — added to all below |
| 5 | before a line starting with `#` (`respect_headings`) |
| 4 | after a blank line (`respect_paragraphs`) |
| 3 | after a newline |
| 2 | after `. `, `! `, `? ` (`respect_sentences`) |
| 1 | after a space |
| 0 | any character boundary |

with ties going to the latest position. Exception: if the cut would land
inside a fenced block that begins after `done` and is no longer than
`L`, the chunk ends at the block's start, so the block goes whole into
the next chunk. The next chunk starts at `max(start, end − V)` rounded up
to a character boundary.

**Invariants** (pinned by a 3000-case randomized test over multi-byte
text, fences, braces, quotes, and random settings, and by
`tests/textbook_invariants.rs`):

1. *Exact slices*: `chunk.text == T[start_char..end_char]`.
2. *Limit*: `chunk.text.len() ≤ L` for `split`, `split_n`, `split_code`,
   `split_by`.
3. *Coverage*: chunks are ordered, each extends past the previous end,
   and the union is `[0, |T|)`. With `V = 0` (and always for `split_n`
   and `split_code`) the texts concatenate to `T`.
4. *Termination*: each chunk advances `done` by at least one character,
   because `L ≥ 4` bytes holds any UTF-8 character.

**`split_n(text, n)`**: targets at multiples of `⌊|T|/n⌋`, each pulled
back to just after the last `. ` before it (if `respect_sentences`);
the last part runs to the end. A part longer than `L` is re-split
without overlap, so the result can have more than `n` chunks; a short
input gives fewer. `n ≤ 1` is plain `split`.

**`split_by(text, delim)`**: `str::split` on the delimiter; delimiters
and empty parts are dropped; each part is cut with the greedy rule (with
overlap inside a part); every chunk gets `metadata["delimiter"]`. An
empty delimiter is plain `split`.

**`split_code(code)`**: a small lexer tracks brace depth outside
`"…"`/`'…'` literals, `//`/`#` line comments, and `/* */` block
comments; it proposes a cut after every newline and closing brace at
depth 0. Pieces whose trimmed text is shorter than `min_chunk_size`
bytes are merged into the following piece; pieces over `L` are re-split
without overlap. Heuristic limits: a `'` opens a literal only if closed
within two characters (so Rust lifetimes are safe), raw strings, Python
triple quotes, and nested block comments are not understood, and `#`
always starts a comment.

**`ChunkType`** is decided from the trimmed text by the first matching
rule: `Code` (starts with three backticks or contains `fn `, `def `,
`function `, `class `), `Heading` (starts with `#`), `List` (non-empty,
every line a `- `/`* `/`• ` bullet), `Table` (≥ 2 lines with `|`),
`Paragraph` (≤ 2 lines), else `Text` (including blank text).

## Worked example

With `max_tokens = 16`, `chars_per_token = 1.0`, no overlap, `L = 16`.
The text `"Aa bb cc. Dd ee ff. Gg hh ii. "` is 30 bytes; each sentence is
10 bytes including its trailing space. First room: bytes `[0, 16]`;
candidates are the second half, positions 9–16; position 10 is after
`. ` (rank 2 + 6 = 8), the best, so chunk 1 is bytes `0..10`. Room 2 is
`[10, 26]`, candidates 19–26; position 20 is after `. `, so chunk 2 is
`10..20`. The remaining 10 bytes fit: chunk 3 is `20..30`. Each
`token_estimate` is `⌈10 / 1.0⌉ = 10`.

```rust
use plato_tile_split::{ChunkType, SplitConfig, TileSplit};

let splitter = TileSplit::new(SplitConfig {
    max_tokens: 16,
    overlap_tokens: 0,
    chars_per_token: 1.0,
    ..Default::default()
});
let text = "Aa bb cc. Dd ee ff. Gg hh ii. ";
let chunks = splitter.split(text);
let parts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
assert_eq!(parts, ["Aa bb cc. ", "Dd ee ff. ", "Gg hh ii. "]);
assert_eq!((chunks[1].start_char, chunks[1].end_char), (10, 20));
assert_eq!(chunks[1].token_estimate, 10);
assert_eq!(chunks[0].chunk_type, ChunkType::Paragraph);

// Longer prose: every chunk within the limit, and they join back exactly.
let long = "One sentence here. Another one there. ".repeat(8);
let chunks = splitter.split(&long);
assert!(chunks.iter().all(|c| c.text.len() <= 16));
assert_eq!(chunks.iter().map(|c| c.text.as_str()).collect::<String>(), long);

// A fenced block that fits the limit is kept whole.
let wide = TileSplit::new(SplitConfig { max_tokens: 100, chars_per_token: 1.0, overlap_tokens: 0, ..Default::default() });
let block = "```\nlet a = 1;\n\nlet b = 2;\n```\n";
let doc = format!("{}\n{block}tail", "Some words here. ".repeat(5));
assert!(wide.split(&doc).iter().any(|c| c.text.contains(block)));
```

## API guide

| Item | What it does | Failure mode |
|---|---|---|
| `SplitConfig { max_tokens, overlap_tokens, min_chunk_size, respect_sentences, respect_paragraphs, respect_headings, code_aware, chars_per_token }` | settings; `Default` = 256, 32, 50, true, true, true, true, 4.0 | none; bad `chars_per_token` → 4.0 |
| `TileSplit::new(config: SplitConfig) -> TileSplit` | build a splitter | none |
| `split(&self, text: &str) -> Vec<Chunk>` | greedy split with overlap | none; `""` → `[]` |
| `split_n(&self, text: &str, n: usize) -> Vec<Chunk>` | ≈ `n` equal parts, no overlap | none |
| `split_by(&self, text: &str, delimiter: &str) -> Vec<Chunk>` | split on a delimiter, then by limit | none |
| `split_code(&self, code: &str) -> Vec<Chunk>` | brace-depth split, no overlap, all `Code` | none |
| `stats(&self, text: &str, chunks: &[Chunk]) -> SplitStats` | counts and means (bytes) | none; no chunks → zeros |

`Chunk { text: String, start_char: usize, end_char: usize,
token_estimate: usize, chunk_type: ChunkType, metadata: HashMap<String,
String> }` and `SplitStats { input_chars, input_tokens_est, chunks,
avg_chunk_tokens, avg_chunk_chars, max_chunk_chars, min_chunk_chars }`
are serde-serialisable. No function returns `Result` or `Option`, and
none panics (the randomized test exercises zero limits, NaN
`chars_per_token`, multi-byte text, and unbalanced fences/braces).

Cost: `split` examines each candidate position once per chunk, with a
binary search over fenced blocks per candidate — `O(|T| log B)` for `B`
fenced blocks, plus `O(|T|)` copying. `split_code` is one linear lexer
pass plus `split`.

## Honest limitations

- Byte limit, not token limit: the estimate is only as good as
  `chars_per_token` for your text and tokenizer (4 bytes/token is a
  common rule of thumb for English with BPE tokenizers; it is wrong for
  CJK text, code, and emoji-heavy text).
- Cuts are searched only in the second half of the room, so a chunk is
  at least about `L/2` bytes unless the input ends, a fitting fenced
  block forces an early cut, or the overlap is large.
- Fence detection is line-based: a line whose trimmed start is three
  backticks toggles a block; an unclosed fence runs to the end of the
  input. Tilde fences are not recognised.
- `split_code` and `ChunkType` are heuristics (documented rules above),
  not parsers; prose containing `class ` is labelled `Code`.
- `split_n` only pulls back to `. ` (not `!`/`?`), and only when
  `respect_sentences` is on.
- Chunks own copies of their text; memory use is about `|T|·(1 + V/L)`
  plus per-chunk overhead.

Corrected in 0.2.1: whitespace-only chunks were labelled `List` (a
vacuous "every line is a bullet" check on empty text); they are now
`Text`. The unused `serde_json` dependency was removed.

## Not this? Look next

- Need exact token counts or streaming tokens? Use a tokenizer for your
  model; [token-stream](https://github.com/SuperInstance/token-stream)
  handles token streaming during inference. This crate only estimates.
- Need to find near-duplicate chunks after splitting? Use
  [plato-tile-dedup](https://github.com/SuperInstance/plato-tile-dedup).
- Need to retrieve the chunk that answers a query? Use
  [plato-tile-search](https://github.com/SuperInstance/plato-tile-search)
  or embeddings from [plato-embed](https://github.com/SuperInstance/plato-embed).
- Need to split a numeric signal, not text? Windowing belongs with
  [plato-filter](https://github.com/SuperInstance/plato-filter) or
  [lau-signal-processing](https://github.com/SuperInstance/lau-signal-processing).

Arriving from one of those because your text is too long for one tile?
Start at *Worked example*.

## Goes with

- Recipe — *document to searchable tiles*: `&str` document →
  `TileSplit::split` → `Vec<Chunk>` (`text`, byte offsets) →
  [plato-tile-dedup](https://github.com/SuperInstance/plato-tile-dedup)
  (drop repeats) →
  [plato-tile-encoder](https://github.com/SuperInstance/plato-tile-encoder)
  (JSON/binary) → [plato-tile-search](https://github.com/SuperInstance/plato-tile-search).
- Recipe — *bulk ingestion*: many documents →
  [plato-tile-batch](https://github.com/SuperInstance/plato-tile-batch)
  for validation/partitioning, with this crate producing the chunks.
- The byte offsets let a caller map any chunk back to the source
  document (`&doc[c.start_char..c.end_char]`). The SuperInstance synergy
  catalog (`PARTS.jsonl`, `INTERCONNECTIONS.md`) carries this crate's
  entry.

## Help improve / expand

Each item is one sitting; done = `cargo test --all-targets` passes with
the new test, and the existing randomized test still passes.

- **Pluggable token counter.** Add `split_with(&self, text, count:
  impl Fn(&str) -> usize)` that enforces a token limit with a caller's
  tokenizer. Pin: with `count = |s| s.len()` it matches `split` with
  `chars_per_token = 1.0`.
- **Tilde fences.** Teach `fenced_blocks` `~~~`. Pin: a fitting `~~~`
  block is kept whole, as in `a_code_block_that_fits_is_kept_whole`.
- **`split_n` on `!`/`?`.** Extend `last_sentence_end`. Pin: a text of
  `?`-terminated questions splits on question boundaries.
- **Borrowing chunks.** A `ChunkRef<'a>` with `&'a str` to avoid copies.
  Pin: the same offsets as `split` on the randomized corpus.

## References

- Python's `textwrap` and LangChain's `RecursiveCharacterTextSplitter`
  (langchain-text-splitters, 2023–2024) are the familiar prior designs:
  recursive separator lists with a size limit. This crate's ranked-cut
  rule is a single-pass variant with exact-slice and limit invariants.
- Unicode Consortium. *The Unicode Standard*, ch. 3, UTF-8 encoding
  form (character-boundary rules used for every offset).
- CommonMark Spec 0.31.2 (2024), §4.5 Fenced code blocks (the
  backtick-fence convention approximated here).

MIT. Dependency: `serde`.
