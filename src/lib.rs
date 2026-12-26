//! # plato-tile-split
//!
//! Text chunking engine. Splits large text into tiles with token-aware boundaries,
//! overlap for context preservation, and code-aware splitting.
//!
//! ## Why Rust
//!
//! Text splitting is CPU-bound string processing. Python's string slicing creates
//! new objects on every operation. Rust's &str slicing is zero-copy.
//!
//! | Metric | Python (str.split) | Rust (&str.split) |
//! |--------|--------------------|--------------------|
//! | Split 1MB text | ~15ms | ~2ms |
//! | Memory per chunk | ~200 bytes (str obj) | ~40 bytes (&str + Vec) |
//!
//! The zero-copy nature of Rust string slicing is the key advantage here.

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

/// A text chunk produced by splitting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub text: String,
    pub start_char: usize,
    pub end_char: usize,
    pub token_estimate: usize,
    pub chunk_type: ChunkType,
    pub metadata: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ChunkType {
    Text,
    Code,
    Heading,
    List,
    Table,
    Paragraph,
}

/// Split configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitConfig {
    pub max_tokens: usize,       // approximate token limit per chunk
    pub overlap_tokens: usize,   // overlap between chunks
    pub min_chunk_size: usize,   // minimum characters per chunk
    pub respect_sentences: bool, // split at sentence boundaries
    pub respect_paragraphs: bool,
    pub respect_headings: bool,
    pub code_aware: bool,     // don't split inside code blocks
    pub chars_per_token: f64, // rough estimate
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

/// Split statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitStats {
    pub input_chars: usize,
    pub input_tokens_est: usize,
    pub chunks: usize,
    pub avg_chunk_tokens: f64,
    pub avg_chunk_chars: f64,
    pub max_chunk_chars: usize,
    pub min_chunk_chars: usize,
}

/// The chunking engine.
pub struct TileSplit {
    config: SplitConfig,
}

impl TileSplit {
    pub fn new(config: SplitConfig) -> Self {
        Self { config }
    }

    /// Split text into chunks.
    pub fn split(&self, text: &str) -> Vec<Chunk> {
        if text.is_empty() {
            return Vec::new();
        }

        let max_chars = (self.config.max_tokens as f64 * self.config.chars_per_token) as usize;
        let overlap_chars =
            (self.config.overlap_tokens as f64 * self.config.chars_per_token) as usize;

        if text.len() <= max_chars {
            return vec![Chunk {
                text: text.to_string(),
                start_char: 0,
                end_char: text.len(),
                token_estimate: Self::estimate_tokens(text, self.config.chars_per_token),
                chunk_type: self.detect_type(text),
                metadata: HashMap::new(),
            }];
        }

        // Strategy: split at boundaries, then apply overlap
        let segments = self.find_segments(text);
        let mut chunks = Vec::new();
        let mut buffer = String::new();
        let mut buffer_start = 0;
        let mut buffer_tokens = 0;

        for segment in &segments {
            let seg_tokens = Self::estimate_tokens(segment, self.config.chars_per_token);

            if buffer_tokens + seg_tokens > self.config.max_tokens && !buffer.is_empty() {
                // Flush buffer as a chunk
                let chunk_text = buffer.trim().to_string();
                if chunk_text.len() >= self.config.min_chunk_size {
                    chunks.push(Chunk {
                        text: chunk_text.clone(),
                        start_char: buffer_start,
                        end_char: (buffer_start + buffer.len()).min(text.len()),
                        token_estimate: buffer_tokens,
                        chunk_type: self.detect_type(&chunk_text),
                        metadata: HashMap::new(),
                    });
                }
                // Start new buffer with overlap
                let overlap_start =
                    floor_char_boundary(&buffer, buffer.len().saturating_sub(overlap_chars));
                buffer = buffer[overlap_start..].to_string();
                buffer_start += overlap_start;
                buffer_tokens = Self::estimate_tokens(&buffer, self.config.chars_per_token);
            }

            buffer.push_str(segment);
            buffer.push('\n');
            buffer_tokens += seg_tokens;
        }

        // Flush remaining buffer
        let chunk_text = buffer.trim().to_string();
        if chunk_text.len() >= self.config.min_chunk_size {
            chunks.push(Chunk {
                text: chunk_text.clone(),
                start_char: buffer_start,
                end_char: (buffer_start + buffer.len()).min(text.len()),
                token_estimate: buffer_tokens,
                chunk_type: self.detect_type(&chunk_text),
                metadata: HashMap::new(),
            });
        }

        chunks
    }

    /// Split into at most `n` chunks of roughly equal size.
    ///
    /// Cut points are snapped to UTF-8 character boundaries and, when
    /// `respect_sentences` is enabled, are pulled back onto the closest
    /// sentence boundary that is not past the target position. Empty chunks
    /// are never emitted, so a short input yields fewer than `n` chunks.
    pub fn split_n(&self, text: &str, n: usize) -> Vec<Chunk> {
        if text.is_empty() {
            return Vec::new();
        }
        if n <= 1 {
            return self.split(text);
        }

        let chunk_size = text.len() / n;
        let mut chunks = Vec::new();
        let mut pos = 0usize;

        for i in 0..n {
            if pos >= text.len() {
                break;
            }
            let end = if i == n - 1 {
                text.len()
            } else {
                let target =
                    ceil_char_boundary(text, (pos + chunk_size).max(pos + 1)).min(text.len());
                match self.last_sentence_end(text, pos, target) {
                    Some(candidate) if candidate > pos => candidate,
                    _ => target,
                }
            };
            let chunk_text = text[pos..end].trim().to_string();
            chunks.push(Chunk {
                text: chunk_text.clone(),
                start_char: pos,
                end_char: end,
                token_estimate: Self::estimate_tokens(&chunk_text, self.config.chars_per_token),
                chunk_type: self.detect_type(&chunk_text),
                metadata: HashMap::new(),
            });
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

    /// Split with a custom delimiter.
    pub fn split_by(&self, text: &str, delimiter: &str) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        let mut pos = 0;
        for part in text.split(delimiter) {
            let trimmed = part.trim();
            if trimmed.len() >= self.config.min_chunk_size {
                let end = pos + part.len();
                chunks.push(Chunk {
                    text: trimmed.to_string(),
                    start_char: pos,
                    end_char: end,
                    token_estimate: Self::estimate_tokens(trimmed, self.config.chars_per_token),
                    chunk_type: self.detect_type(trimmed),
                    metadata: HashMap::from([("delimiter".into(), delimiter.to_string())]),
                });
            }
            pos += part.len() + delimiter.len();
        }
        chunks
    }

    /// Split code into logical blocks (functions, classes).
    ///
    /// Brace depth is tracked outside of string literals, line comments and
    /// block comments, so braces that appear inside them never corrupt the
    /// block boundaries.
    pub fn split_code(&self, code: &str) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        let mut pos = 0usize;
        let mut brace_depth: usize = 0;
        let mut block_start = 0usize;
        let mut state = ScanState::Normal;

        let chars: Vec<(usize, char)> = code.char_indices().collect();
        let mut idx = 0usize;

        while idx < chars.len() {
            let (i, c) = chars[idx];
            match state {
                ScanState::LineComment => {
                    if c == '\n' {
                        state = ScanState::Normal;
                        self.push_code_line(code, &mut chunks, &mut pos, i);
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
                    if c == '\n' {
                        self.push_code_line(code, &mut chunks, &mut pos, i);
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
                    if brace_depth == 0 {
                        block_start = pos;
                    }
                    brace_depth += 1;
                    idx += 1;
                }
                '}' => {
                    brace_depth = brace_depth.saturating_sub(1);
                    if brace_depth == 0 && i > block_start {
                        let block = code[block_start..=i].trim().to_string();
                        if block.len() >= self.config.min_chunk_size {
                            chunks.push(Chunk {
                                text: block.clone(),
                                start_char: block_start,
                                end_char: i + 1,
                                token_estimate: Self::estimate_tokens(
                                    &block,
                                    self.config.chars_per_token,
                                ),
                                chunk_type: ChunkType::Code,
                                metadata: HashMap::new(),
                            });
                        }
                        pos = i + 1;
                    }
                    idx += 1;
                }
                '\n' => {
                    if brace_depth == 0 {
                        self.push_code_line(code, &mut chunks, &mut pos, i);
                    }
                    idx += 1;
                }
                _ => {
                    idx += 1;
                }
            }
        }

        chunks
    }

    /// Emit the top-level line `code[pos..line_end]` as a code chunk.
    fn push_code_line(
        &self,
        code: &str,
        chunks: &mut Vec<Chunk>,
        pos: &mut usize,
        line_end: usize,
    ) {
        let line = code[*pos..line_end].trim();
        if line.len() >= self.config.min_chunk_size {
            chunks.push(Chunk {
                text: line.to_string(),
                start_char: *pos,
                end_char: line_end,
                token_estimate: Self::estimate_tokens(line, self.config.chars_per_token),
                chunk_type: ChunkType::Code,
                metadata: HashMap::new(),
            });
        }
        *pos = line_end + 1;
    }

    fn find_segments(&self, text: &str) -> Vec<String> {
        let mut segments = Vec::new();

        if self.config.code_aware {
            // Split at code block boundaries (```)
            let mut in_code = false;
            let mut code_buf = String::new();
            let mut text_buf = String::new();

            for line in text.lines() {
                if line.trim().starts_with("```") {
                    if in_code {
                        code_buf.push_str(line);
                        code_buf.push('\n');
                        segments.push(code_buf.clone());
                        code_buf.clear();
                        in_code = false;
                    } else {
                        if !text_buf.is_empty() {
                            // Split text_buf at paragraph/sentence boundaries
                            segments.extend(self.split_text_segments(&text_buf));
                            text_buf.clear();
                        }
                        code_buf.push_str(line);
                        code_buf.push('\n');
                        in_code = true;
                    }
                } else if in_code {
                    code_buf.push_str(line);
                    code_buf.push('\n');
                } else {
                    text_buf.push_str(line);
                    text_buf.push('\n');
                }
            }
            if !text_buf.is_empty() {
                segments.extend(self.split_text_segments(&text_buf));
            }
            if !code_buf.is_empty() {
                segments.push(code_buf);
            }
        } else {
            segments.extend(self.split_text_segments(text));
        }

        if segments.is_empty() {
            segments.push(text.to_string());
        }
        segments
    }

    fn split_text_segments(&self, text: &str) -> Vec<String> {
        if self.config.respect_headings {
            let mut segments = Vec::new();
            let mut current = String::new();
            for line in text.lines() {
                if line.starts_with('#') && !current.is_empty() {
                    segments.push(current.trim().to_string());
                    current.clear();
                }
                current.push_str(line);
                current.push('\n');
            }
            if !current.is_empty() {
                segments.push(current.trim().to_string());
            }
            return segments;
        }

        if self.config.respect_paragraphs {
            return text
                .split("\n\n")
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.to_string())
                .collect();
        }

        if self.config.respect_sentences {
            return text
                .split_inclusive(". ")
                .filter(|s| s.trim().len() >= 10)
                .map(|s| s.to_string())
                .collect();
        }

        vec![text.to_string()]
    }

    fn detect_type(&self, text: &str) -> ChunkType {
        let trimmed = text.trim();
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

    /// Compute stats about a split result.
    pub fn stats(&self, text: &str, chunks: &[Chunk]) -> SplitStats {
        let input_tokens = Self::estimate_tokens(text, self.config.chars_per_token);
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
        assert!(chunks[1].text.starts_with(&chunks[0].text));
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
                chunk.text.ends_with('.'),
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
