# Changelog

## 0.2.0

Release date: see crates.io.

### Changed (breaking)
- Chunks are exact slices of the input, not trimmed, and none is dropped for being short.
- `split_n` splits a part further when it is over the limit.
- Overlap is at most half the limit.

### Fixed
- Prose without headings is split.
- No chunk is longer than the limit.
