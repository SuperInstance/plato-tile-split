//! # plato-tile-split
//!
//! Text chunking: splits a `&str` into byte-bounded chunks that prefer
//! heading, paragraph, line, sentence, and word boundaries, with optional
//! overlap, fenced-code-block awareness, and brace-depth splitting of
//! source code.
//!
//! Every chunk is an exact slice of the input (`start_char` and `end_char` are
//! byte offsets), no chunk is longer than the limit, and nothing is dropped.
//! The limit is `max_tokens * chars_per_token` bytes, and at least 4 bytes so
//! that any character fits. Token counts are estimates from the byte length.
//!
//! The README below is the crate's textbook chapter; its examples run as
//! doctests.
#![warn(missing_docs)]

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Scanner state used while walking source code in `split_code`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanState {
    Normal,
    String(char),
    LineComment,
    BlockComment,
}

/// Round a byte index down to the nearest UTF-8 character boundary.
///
/// A byte offset that falls inside a multi-byte character cannot be used to
/// slice a `str`, so every computed offset is snapped to a real boundary.
fn floor_char_boundary(text: &str, index: usize) -> usize {
    let mut idx = index.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Round a byte index up to the nearest UTF-8 character boundary.
fn ceil_char_boundary(text: &str, index: usize) -> usize {
    let mut idx = index.min(text.len());
    while idx < text.len() && !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Byte ranges of fenced code blocks; an unclosed block runs to the end.
fn fenced_blocks(text: &str) -> Vec<(usize, usize)> {
    let mut blocks = Vec::new();
    let mut open = None;
    let mut pos = 0;
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with("```") {
            match open.take() {
                Some(start) => blocks.push((start, pos + line.len())),
                None => open = Some(pos),
            }
        }
        pos += line.len();
    }
    if let Some(start) = open {
        blocks.push((start, text.len()));
    }
    blocks
}

/// A text chunk produced by splitting: an owned copy of
/// `input[start_char..end_char]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    /// The chunk text, an exact (untrimmed) slice of the input.
    pub text: String,
    /// Start offset in the input, in **bytes** (despite the name).
    pub start_char: usize,
    /// End offset (exclusive) in the input, in **bytes**.
    pub end_char: usize,
    /// `ceil(text.len() / chars_per_token)` — an estimate from the byte
    /// length, not a tokenizer count.
    pub token_estimate: usize,
    /// Heuristic content label (see [`ChunkType`]); `split_code` always
    /// sets [`ChunkType::Code`].
    pub chunk_type: ChunkType,
    /// Free-form metadata. Only [`TileSplit::split_by`] fills it (key
    /// `"delimiter"`); every other method leaves it empty.
    pub metadata: HashMap<String, String>,
}

/// Heuristic content label of a chunk, decided from its trimmed text by
/// the first rule that matches, in this order:
///
/// 1. `Code` — starts with three backticks, or contains `fn `, `def `,
///    `function `, or `class ` anywhere (so prose mentioning "the class "
///    is labelled `Code`);
/// 2. `Heading` — starts with `#`;
/// 3. `List` — non-empty, and every line starts with `- `, `* `, or `• `;
/// 4. `Table` — at least 2 lines contain `|`;
/// 5. `Paragraph` — at most 2 lines;
/// 6. `Text` — everything else, including whitespace-only chunks.
///
/// A keyword/prefix heuristic, not a Markdown or language parser.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ChunkType {
    /// Fallback: more than 2 lines, no other rule matched; or blank.
    Text,
    /// Fenced code or a code keyword was seen.
    Code,
    /// Starts with `#`.
    Heading,
    /// Every line is a bullet item.
    List,
    /// Two or more lines with `|`.
    Table,
    /// One or two lines.
    Paragraph,
}

/// Split configuration. The byte limit per chunk is
/// `max(4, floor(max_tokens · chars_per_token))`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitConfig {
    /// Approximate token limit per chunk (default 256).
    pub max_tokens: usize,
    /// Overlap between consecutive chunks of `split`, in tokens; capped at
    /// half the byte limit (default 32). `split_n` and `split_code` never
    /// overlap.
    pub overlap_tokens: usize,
    /// `split_code` only: top-level pieces whose trimmed text is shorter
    /// than this many bytes are joined to the next piece (default 50).
    pub min_chunk_size: usize,
    /// Prefer cutting after `. `, `! `, `? ` (default true).
    pub respect_sentences: bool,
    /// Prefer cutting at blank lines (default true).
    pub respect_paragraphs: bool,
    /// Prefer cutting before a line starting with `#` (default true).
    pub respect_headings: bool,
    /// Treat fenced (three-backtick) blocks as units: a block that fits the
    /// limit is not broken; a longer one is cut, as a last resort, inside
    /// (default true).
    pub code_aware: bool,
    /// Bytes per token (default 4.0). A value that is not positive and
    /// finite is replaced by 4.0.
    pub chars_per_token: f64,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            overlap_tokens: 32,
            min_chunk_size: 50,
            respect_sentences: true,
            respect_paragraphs: true,
            respect_headings: true,
            code_aware: true,
            chars_per_token: 4.0,
        }
    }
}

/// Split statistics. All "chars" quantities are byte counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitStats {
    /// Input length in bytes.
    pub input_chars: usize,
    /// `ceil(input bytes / chars_per_token)`.
    pub input_tokens_est: usize,
    /// Number of chunks.
    pub chunks: usize,
    /// Mean `token_estimate` (0.0 for no chunks).
    pub avg_chunk_tokens: f64,
    /// Mean chunk length in bytes (0.0 for no chunks).
    pub avg_chunk_chars: f64,
    /// Longest chunk in bytes (0 for no chunks).
    pub max_chunk_chars: usize,
    /// Shortest chunk in bytes (0 for no chunks).
    pub min_chunk_chars: usize,
}

/// The chunking engine: a [`SplitConfig`] plus the splitting methods.
pub struct TileSplit {
    config: SplitConfig,
}

impl TileSplit {
    /// Create a splitter. Never fails; out-of-range `chars_per_token` is
    /// replaced by 4.0 at use.
    pub fn new(config: SplitConfig) -> Self {
        Self { config }
    }

    fn chars_per_token(&self) -> f64 {
        let c = self.config.chars_per_token;
        if c > 0.0 && c.is_finite() {
            c
        } else {
            4.0
        }
    }

    /// Longest chunk in bytes.
    fn max_bytes(&self) -> usize {
        ((self.config.max_tokens as f64 * self.chars_per_token()) as usize).max(4)
    }

    fn chunk(&self, text: &str, start: usize, end: usize) -> Chunk {
        let slice = &text[start..end];
        Chunk {
            text: slice.to_string(),
            start_char: start,
            end_char: end,
            token_estimate: Self::estimate_tokens(slice, self.chars_per_token()),
            chunk_type: self.detect_type(slice),
            metadata: HashMap::new(),
        }
    }

    /// Where to end a chunk that may reach `limit` and must pass `done`.
    fn cut(&self, text: &str, done: usize, limit: usize, blocks: &[(usize, usize)]) -> usize {
        // A code block that fits in a chunk of its own is not broken.
        let max = self.max_bytes();
        let holding = blocks.partition_point(|&(start, _)| start < limit);
        if let Some(&(start, end)) = blocks[..holding].last() {
            if end > limit && start > done && end - start <= max {
                return start;
            }
        }
        let bytes = text.as_bytes();
        let c = &self.config;
        let mut best = (0, limit);
        for at in done + (limit - done) / 2 + 1..=limit {
            if !text.is_char_boundary(at) {
                continue;
            }
            let before = &bytes[..at];
            let line = before.ends_with(b"\n");
            let mut rank = if c.respect_headings && line && bytes.get(at) == Some(&b'#') {
                5
            } else if c.respect_paragraphs
                && (before.ends_with(b"\n\n") || before.ends_with(b"\n\r\n"))
            {
                4
            } else if line {
                3
            } else if c.respect_sentences
                && [b". ", b"! ", b"? "].iter().any(|e| before.ends_with(*e))
            {
                2
            } else if before.ends_with(b" ") {
                1
            } else {
                0
            };
            // Cuts inside a code block come after all others.
            let inside = blocks.partition_point(|&(start, _)| start < at);
            if blocks[..inside].last().is_none_or(|&(_, end)| at >= end) {
                rank += 6;
            }
            if rank >= best.0 {
                best = (rank, at);
            }
        }
        best.1
    }

    /// Append chunks covering `text[from..to]`, with overlap.
    fn split_range(
        &self,
        text: &str,
        from: usize,
        to: usize,
        blocks: &[(usize, usize)],
        chunks: &mut Vec<Chunk>,
    ) {
        let max = self.max_bytes();
        let overlap =
            ((self.config.overlap_tokens as f64 * self.chars_per_token()) as usize).min(max / 2);
        let (mut start, mut done) = (from, from);
        while done < to {
            let mut limit = floor_char_boundary(text, start.saturating_add(max));
            if limit <= done {
                // No room left after the overlap for the next character.
                start = done;
                limit = floor_char_boundary(text, start.saturating_add(max));
            }
            let end = if to <= limit {
                to
            } else {
                self.cut(text, done, limit, blocks)
            };
            chunks.push(self.chunk(text, start, end));
            done = end;
            start = ceil_char_boundary(text, end.saturating_sub(overlap).max(start));
        }
    }

    fn blocks(&self, text: &str) -> Vec<(usize, usize)> {
        if self.config.code_aware {
            fenced_blocks(text)
        } else {
            Vec::new()
        }
    }

    /// Split text into chunks of at most the byte limit.
    ///
    /// Chunks are consecutive slices; with `overlap_tokens > 0` each chunk
    /// after the first starts up to `overlap` bytes before the previous one
    /// ended. Each cut is placed in the second half of the available room,
    /// at the best-ranked position: outside a fenced block first, then
    /// before a `#` line, after a blank line, after a newline, after a
    /// sentence end, after a space, anywhere (latest position wins ties).
    /// Exception: if the cut would fall inside a fenced block that starts
    /// after the previous cut and fits the limit on its own, the chunk ends
    /// at the block's start instead (possibly in the first half).
    /// Empty input gives no chunks. Never panics.
    pub fn split(&self, text: &str) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        self.split_range(text, 0, text.len(), &self.blocks(text), &mut chunks);
        chunks
    }

    /// Split into `n` parts of roughly equal size, without overlap.
    ///
    /// `n ≤ 1` behaves exactly like [`split`](Self::split) (including its
    /// overlap).
    /// Cut points are snapped to UTF-8 character boundaries and, when
    /// `respect_sentences` is enabled, are pulled back onto the closest
    /// sentence boundary that is not past the target position. A short input
    /// yields fewer than `n` chunks. A part longer than the limit is split
    /// again, so there can be more than `n`.
    pub fn split_n(&self, text: &str, n: usize) -> Vec<Chunk> {
        if n <= 1 {
            return self.split(text);
        }
        let blocks = self.blocks(text);
        let chunk_size = (text.len() / n).max(1);
        let mut chunks = Vec::new();
        let mut pos = 0usize;
        for i in 0..n {
            if pos >= text.len() {
                break;
            }
            let end = if i == n - 1 {
                text.len()
            } else {
                let target = ceil_char_boundary(text, pos + chunk_size);
                match self.last_sentence_end(text, pos, target) {
                    Some(candidate) if candidate > pos => candidate,
                    _ => target,
                }
            };
            if end - pos <= self.max_bytes() {
                chunks.push(self.chunk(text, pos, end));
            } else {
                let mut part = Vec::new();
                self.split_range(text, pos, end, &blocks, &mut part);
                // keep the parts free of overlap
                let mut done = pos;
                for c in part {
                    chunks.push(self.chunk(text, done, c.end_char));
                    done = c.end_char;
                }
            }
            pos = end;
        }
        chunks
    }

    /// End offset of the last sentence boundary inside `text[pos..target]`.
    ///
    /// Returns `None` when sentence awareness is disabled or when the window
    /// holds no sentence terminator.
    fn last_sentence_end(&self, text: &str, pos: usize, target: usize) -> Option<usize> {
        if !self.config.respect_sentences || target <= pos {
            return None;
        }
        let window = &text[pos..target];
        let idx = window.rfind(". ")?;
        let candidate = pos + idx + 2;
        if candidate > target {
            None
        } else {
            Some(candidate)
        }
    }

    /// Split with a custom delimiter. The delimiters and empty parts are left
    /// out; a part longer than the limit is split further.
    pub fn split_by(&self, text: &str, delimiter: &str) -> Vec<Chunk> {
        if delimiter.is_empty() {
            return self.split(text);
        }
        let blocks = self.blocks(text);
        let mut chunks = Vec::new();
        let mut pos = 0;
        for part in text.split(delimiter) {
            self.split_range(text, pos, pos + part.len(), &blocks, &mut chunks);
            pos += part.len() + delimiter.len();
        }
        for chunk in &mut chunks {
            chunk
                .metadata
                .insert("delimiter".into(), delimiter.to_string());
        }
        chunks
    }

    /// Split code into logical blocks (functions, classes): cut after each
    /// newline and each closing brace at brace depth 0, then join pieces
    /// shorter than `min_chunk_size`, then split any piece over the limit.
    /// No overlap; every chunk is labelled [`ChunkType::Code`].
    ///
    /// Brace depth is tracked outside of string literals, line comments and
    /// block comments, so braces that appear inside them never corrupt the
    /// block boundaries. Pieces shorter than `min_chunk_size` are joined to
    /// their neighbours. Heuristic lexing: `#` starts a line comment (so a
    /// Rust `#[attr]` line is skipped, harmlessly), `'` opens a literal only
    /// when closed within two characters (lifetimes are safe), and
    /// raw strings, Python triple quotes, and nested block comments are not
    /// understood.
    pub fn split_code(&self, code: &str) -> Vec<Chunk> {
        // Ends of top-level lines and blocks
        let mut cuts = Vec::new();
        let mut brace_depth: usize = 0;
        let mut state = ScanState::Normal;

        let chars: Vec<(usize, char)> = code.char_indices().collect();
        let mut idx = 0usize;

        while idx < chars.len() {
            let (i, c) = chars[idx];
            match state {
                ScanState::LineComment => {
                    if c == '\n' {
                        state = ScanState::Normal;
                        if brace_depth == 0 {
                            cuts.push(i + 1);
                        }
                    }
                    idx += 1;
                    continue;
                }
                ScanState::BlockComment => {
                    if c == '*' && chars.get(idx + 1).map(|(_, ch)| *ch) == Some('/') {
                        idx += 2;
                        state = ScanState::Normal;
                        continue;
                    }
                    idx += 1;
                    continue;
                }
                ScanState::String(quote) => {
                    if c == '\\' {
                        idx += 2;
                        continue;
                    }
                    if c == quote {
                        state = ScanState::Normal;
                    }
                    idx += 1;
                    continue;
                }
                ScanState::Normal => {}
            }

            match c {
                '/' if chars.get(idx + 1).map(|(_, ch)| *ch) == Some('/') => {
                    idx += 2;
                    state = ScanState::LineComment;
                }
                '/' if chars.get(idx + 1).map(|(_, ch)| *ch) == Some('*') => {
                    idx += 2;
                    state = ScanState::BlockComment;
                }
                '#' => {
                    idx += 1;
                    state = ScanState::LineComment;
                }
                '"' => {
                    idx += 1;
                    state = ScanState::String('"');
                }
                '\'' => {
                    idx += 1;
                    // A single quote only opens a literal when it is closed
                    // shortly after; otherwise it is a lifetime or an
                    // apostrophe and must not swallow the rest of the file.
                    let literal = matches!(
                        (chars.get(idx), chars.get(idx + 1)),
                        (Some((_, '\\')), _) | (Some(_), Some((_, '\'')))
                    );
                    if literal {
                        state = ScanState::String('\'');
                    }
                }
                '{' => {
                    brace_depth += 1;
                    idx += 1;
                }
                '}' => {
                    brace_depth = brace_depth.saturating_sub(1);
                    if brace_depth == 0 {
                        cuts.push(i + 1);
                    }
                    idx += 1;
                }
                '\n' => {
                    if brace_depth == 0 {
                        cuts.push(i + 1);
                    }
                    idx += 1;
                }
                _ => {
                    idx += 1;
                }
            }
        }
        cuts.push(code.len());

        let mut pieces: Vec<(usize, usize)> = Vec::new();
        let mut start = 0;
        for end in cuts {
            let slice = &code[start..end];
            if slice.trim().len() >= self.config.min_chunk_size.max(1) {
                pieces.push((start, end));
                start = end;
            }
        }
        if start < code.len() {
            match pieces.last_mut() {
                Some(last) if code.len() - last.0 <= self.max_bytes() => last.1 = code.len(),
                _ => pieces.push((start, code.len())),
            }
        }
        let mut chunks = Vec::new();
        for (start, end) in pieces {
            let mut part = Vec::new();
            self.split_range(code, start, end, &[], &mut part);
            let mut done = start;
            for c in part {
                let mut chunk = self.chunk(code, done, c.end_char);
                chunk.chunk_type = ChunkType::Code;
                done = c.end_char;
                chunks.push(chunk);
            }
        }
        chunks
    }

    fn detect_type(&self, text: &str) -> ChunkType {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            // `lines().all(..)` is vacuously true on empty text; blank
            // chunks used to be labelled `List`.
            return ChunkType::Text;
        }
        if trimmed.starts_with("```")
            || trimmed.contains("fn ")
            || trimmed.contains("def ")
            || trimmed.contains("function ")
            || trimmed.contains("class ")
        {
            return ChunkType::Code;
        }
        if trimmed.starts_with('#') {
            return ChunkType::Heading;
        }
        if trimmed.lines().all(|l| {
            l.trim().starts_with("- ") || l.trim().starts_with("* ") || l.trim().starts_with("• ")
        }) {
            return ChunkType::List;
        }
        if trimmed.contains('|') && trimmed.lines().filter(|l| l.contains('|')).count() >= 2 {
            return ChunkType::Table;
        }
        if trimmed.lines().count() <= 2 {
            return ChunkType::Paragraph;
        }
        ChunkType::Text
    }

    fn estimate_tokens(text: &str, chars_per_token: f64) -> usize {
        (text.len() as f64 / chars_per_token).ceil() as usize
    }

    /// Compute stats about a split result (`text` is the input that was
    /// split; only its length is used). Never panics.
    pub fn stats(&self, text: &str, chunks: &[Chunk]) -> SplitStats {
        let input_tokens = Self::estimate_tokens(text, self.chars_per_token());
        let chunk_tokens: Vec<usize> = chunks.iter().map(|c| c.token_estimate).collect();
        let chunk_chars: Vec<usize> = chunks.iter().map(|c| c.text.len()).collect();
        SplitStats {
            input_chars: text.len(),
            input_tokens_est: input_tokens,
            chunks: chunks.len(),
            avg_chunk_tokens: if chunk_tokens.is_empty() {
                0.0
            } else {
                chunk_tokens.iter().sum::<usize>() as f64 / chunks.len() as f64
            },
            avg_chunk_chars: if chunk_chars.is_empty() {
                0.0
            } else {
                chunk_chars.iter().sum::<usize>() as f64 / chunks.len() as f64
            },
            max_chunk_chars: chunk_chars.iter().cloned().max().unwrap_or(0),
            min_chunk_chars: chunk_chars.iter().cloned().min().unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_split() {
        let splitter = TileSplit::new(SplitConfig::default());
        let text = "Hello world. This is a test. Another sentence here.";
        let chunks = splitter.split(text);
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_code_aware() {
        let config = SplitConfig {
            max_tokens: 50,
            code_aware: true,
            chars_per_token: 1.0,
            min_chunk_size: 5,
            ..Default::default()
        };
        let splitter = TileSplit::new(config);
        let text = "Some text.\n\n```python\ndef foo():\n    return 42\n```\n\nMore text.";
        let chunks = splitter.split(text);
        assert!(chunks.len() >= 2);
    }

    #[test]
    fn test_split_n() {
        let splitter = TileSplit::new(SplitConfig::default());
        let text = "One. Two. Three. Four. Five. Six. Seven. Eight.";
        let chunks = splitter.split_n(text, 3);
        assert_eq!(chunks.len(), 3);
    }

    #[test]
    fn test_split_code() {
        let config = SplitConfig {
            min_chunk_size: 10,
            ..Default::default()
        };
        let splitter = TileSplit::new(config);
        let code = "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\nfn mul(a: i32, b: i32) -> i32 {\n    a * b\n}";
        let chunks = splitter.split_code(code);
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|c| c.chunk_type == ChunkType::Code));
    }

    #[test]
    fn test_stats() {
        let splitter = TileSplit::new(SplitConfig::default());
        let text = "Hello world. ".repeat(100);
        let chunks = splitter.split(&text);
        let stats = splitter.stats(&text, &chunks);
        assert!(stats.chunks >= 1);
        assert!(stats.avg_chunk_chars > 0.0);
    }

    #[test]
    fn test_empty() {
        let splitter = TileSplit::new(SplitConfig::default());
        assert!(splitter.split("").is_empty());
    }

    #[test]
    fn test_small_text_no_split() {
        let splitter = TileSplit::new(SplitConfig::default());
        let chunks = splitter.split("Short text.");
        assert_eq!(chunks.len(), 1);
    }

    #[test]
    fn test_split_by_delimiter() {
        let config = SplitConfig {
            min_chunk_size: 1,
            ..Default::default()
        };
        let splitter = TileSplit::new(config);
        let chunks = splitter.split_by("alpha|||beta|||gamma", "|||");
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].text, "alpha");
        assert_eq!(chunks[2].text, "gamma");
        assert_eq!(
            chunks[0].metadata.get("delimiter").map(String::as_str),
            Some("|||")
        );
    }

    #[test]
    fn test_split_overlap_preserves_context() {
        let config = SplitConfig {
            max_tokens: 10,
            overlap_tokens: 50,
            min_chunk_size: 1,
            chars_per_token: 1.0,
            respect_headings: false,
            ..Default::default()
        };
        let splitter = TileSplit::new(config);
        let text = "alpha bravo\n\ncharlie delta\n\necho foxtrot\n\ngolf hotel";
        let chunks = splitter.split(text);
        assert!(chunks.len() >= 2);
        // The old test asked for all of chunk 0 inside chunk 1, over the limit.
        assert!(chunks.iter().all(|c| c.text.len() <= 10));
        assert!(chunks[1].start_char < chunks[0].end_char);
    }

    #[test]
    fn test_split_handles_multibyte_characters() {
        // The overlap cut used to land inside a multi-byte character, which
        // panicked while slicing.
        let config = SplitConfig {
            max_tokens: 10,
            overlap_tokens: 3,
            min_chunk_size: 1,
            chars_per_token: 1.0,
            respect_headings: false,
            ..Default::default()
        };
        let splitter = TileSplit::new(config);
        let text = "x€\n\nx€\n\nx€\n\nx€";
        let chunks = splitter.split(text);
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|c| !c.text.is_empty()));
        assert!(chunks.iter().all(|c| c.text.contains('€')));
    }

    #[test]
    fn test_split_n_handles_multibyte_characters() {
        let splitter = TileSplit::new(SplitConfig::default());
        let text = "€".repeat(10);
        let chunks = splitter.split_n(&text, 3);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| !c.text.is_empty()));
        let rejoined: String = chunks.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(rejoined, text);
    }

    #[test]
    fn test_split_n_never_returns_empty_chunks() {
        let splitter = TileSplit::new(SplitConfig::default());
        assert!(splitter.split_n("", 4).is_empty());
        let chunks = splitter.split_n("Short.", 10);
        assert!(chunks.iter().all(|c| !c.text.is_empty()));
    }

    #[test]
    fn test_split_n_prefers_sentence_boundaries() {
        let splitter = TileSplit::new(SplitConfig::default());
        let text = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota. Kappa lambda mu.";
        let chunks = splitter.split_n(text, 3);
        assert_eq!(chunks.len(), 3);
        for chunk in &chunks[..2] {
            assert!(
                chunk.text.trim_end().ends_with('.'),
                "chunk should end on a sentence boundary: {:?}",
                chunk.text
            );
        }
    }

    #[test]
    fn test_split_code_ignores_braces_in_comments() {
        // An apostrophe in a comment used to turn the rest of the file into a
        // string, which hid every block.
        let config = SplitConfig {
            min_chunk_size: 10,
            ..Default::default()
        };
        let splitter = TileSplit::new(config);
        let code = "// don't worry: { unbalanced\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n";
        let chunks = splitter.split_code(code);
        assert!(chunks.iter().any(|c| c.text.contains("fn add")));
    }

    #[test]
    fn test_split_code_ignores_braces_in_strings() {
        let config = SplitConfig {
            min_chunk_size: 10,
            ..Default::default()
        };
        let splitter = TileSplit::new(config);
        let code = "let s = \"a { b\";\nfn f() -> i32 {\n    1\n}\n";
        let chunks = splitter.split_code(code);
        assert_eq!(chunks.iter().filter(|c| c.text.contains("fn f")).count(), 1);
    }

    #[test]
    fn test_split_code_handles_lifetimes() {
        let config = SplitConfig {
            min_chunk_size: 10,
            ..Default::default()
        };
        let splitter = TileSplit::new(config);
        let code = "fn longest<'a>(a: &'a str, b: &'a str) -> &'a str {\n    a\n}\n";
        let chunks = splitter.split_code(code);
        assert!(chunks.iter().any(|c| c.text.contains("fn longest")));
    }

    #[test]
    fn test_detect_chunk_types() {
        let splitter = TileSplit::new(SplitConfig::default());
        assert_eq!(splitter.detect_type("# Title"), ChunkType::Heading);
        assert_eq!(splitter.detect_type("- one\n- two"), ChunkType::List);
        assert_eq!(
            splitter.detect_type("| a | b |\n| c | d |"),
            ChunkType::Table
        );
        assert_eq!(splitter.detect_type("just one line"), ChunkType::Paragraph);
        assert_eq!(splitter.detect_type("```\ncode\n```"), ChunkType::Code);
    }

    #[test]
    fn test_stats_of_empty_split() {
        let splitter = TileSplit::new(SplitConfig::default());
        let stats = splitter.stats("", &[]);
        assert_eq!(stats.chunks, 0);
        assert_eq!(stats.max_chunk_chars, 0);
        assert_eq!(stats.min_chunk_chars, 0);
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(test)]
mod property_tests {
    use super::*;

    /// Chunks cover `text` in order, each is the slice it says it is and is
    /// within the limit, and dropping the overlaps gives the text back.
    fn check(text: &str, chunks: &[Chunk], limit: usize) {
        let mut rebuilt = String::new();
        for c in chunks {
            assert!(c.text.len() <= limit, "{} > {limit}", c.text.len());
            assert_eq!(c.text, &text[c.start_char..c.end_char]);
            assert!(c.start_char <= rebuilt.len() && c.end_char > rebuilt.len());
            rebuilt.push_str(&text[rebuilt.len()..c.end_char]);
        }
        assert_eq!(rebuilt, text);
    }

    #[test]
    fn random_text_and_settings() {
        let parts = [
            "a", "word ", "é", "€", "😀", ". ", "\n", "\n\n", "# H", "```", "{", "}", "'", "\"",
            "//", "/*", "*/", "\r\n", " ",
        ];
        let mut seed = 3u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let text: String = (0..next(120)).map(|_| parts[next(parts.len())]).collect();
            let config = SplitConfig {
                max_tokens: next(30),
                overlap_tokens: next(40),
                min_chunk_size: next(30),
                respect_sentences: next(2) == 0,
                respect_paragraphs: next(2) == 0,
                respect_headings: next(2) == 0,
                code_aware: next(2) == 0,
                chars_per_token: [0.0, 1.0, 2.5, 4.0, f64::NAN][next(5)],
            };
            let cpt = if config.chars_per_token > 0.0 {
                config.chars_per_token
            } else {
                4.0
            };
            let limit = ((config.max_tokens as f64 * cpt) as usize).max(4);
            let t = TileSplit::new(config);
            check(&text, &t.split(&text), limit);
            check(&text, &t.split_code(&text), limit);
            check(&text, &t.split_n(&text, next(8)), limit);
        }
    }

    #[test]
    fn prose_without_headings_is_split() {
        let text = "This is one sentence. ".repeat(477);
        let chunks = TileSplit::new(SplitConfig::default()).split(&text);
        assert!(chunks.len() >= 11);
        check(&text, &chunks, 1024);
        assert!(chunks[..chunks.len() - 1]
            .iter()
            .all(|c| c.text.ends_with(". ")));
    }

    #[test]
    fn a_code_block_that_fits_is_kept_whole() {
        let block = "```\nlet a = 1;\n\nlet b = 2;\n```\n";
        let text = format!("{}\n{block}tail", "Some words here. ".repeat(5));
        let t = TileSplit::new(SplitConfig {
            max_tokens: 100,
            chars_per_token: 1.0,
            overlap_tokens: 0,
            ..Default::default()
        });
        assert!(t.split(&text).iter().any(|c| c.text.contains(block)));
    }
}
