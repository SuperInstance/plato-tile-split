# plato-tile-split
Decompose tiles by sentence, paragraph, or size.

## Install

```sh
cargo add plato-tile-split
```

This repository also holds a separate Python splitter (`pip install plato-tile-split`). The notes below are about the Rust crate.

## Usage

```rust
use plato_tile_split::{SplitConfig, TileSplit};

let splitter = TileSplit::new(SplitConfig { max_tokens: 16, overlap_tokens: 0, ..Default::default() });
let text = "One sentence here. Another one there. ".repeat(8);
let chunks = splitter.split(&text);
assert!(chunks.iter().all(|c| c.text.len() <= 64));
assert_eq!(chunks.iter().map(|c| c.text.as_str()).collect::<String>(), text);
```

The limit is `max_tokens * chars_per_token` bytes (at least 4); token counts are estimates. Chunks are exact slices of the input, so with no overlap they join back into it. A fenced code block that fits the limit is kept whole. `split_by` leaves out the delimiters. `split_code` finds top-level blocks by counting braces; it is not a parser.

## Version history

- 0.2.0 (see crates.io): long prose is split; non-ASCII text is safe; chunks stay within the limit; nothing is dropped; chunks are no longer trimmed.
- 0.1.0: first release.

## License

MIT
