# Changelog

## 0.2.1

### Fixed
- Whitespace-only chunks were labelled `ChunkType::List` (a vacuous
  "every line is a bullet" check on empty text); they are now `Text`.

### Changed
- Removed the unused `serde_json` dependency.
- README rewritten as a textbook chapter (cut-ranking rule, invariants,
  worked example); ARCHITECTURE.md no longer carries unmeasured timings or
  the false "zero-copy" and "never split inside code blocks" claims.
- `#![warn(missing_docs)]`; `tests/textbook_invariants.rs`.

## 0.2.0

Release date: see crates.io.

### Changed (breaking)
- Chunks are exact slices of the input, not trimmed, and none is dropped for being short.
- `split_n` splits a part further when it is over the limit.
- Overlap is at most half the limit.

### Fixed
- Prose without headings is split.
- No chunk is longer than the limit.
