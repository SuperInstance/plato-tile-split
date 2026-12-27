//! Invariants stated in the README, and regression pins for the
//! corrections made in the textbook pass.

use plato_tile_split::*;

fn cfg(max_tokens: usize, overlap_tokens: usize) -> SplitConfig {
    SplitConfig {
        max_tokens,
        overlap_tokens,
        chars_per_token: 1.0,
        ..Default::default()
    }
}

/// Regression: whitespace-only chunks were labelled `List` because
/// `lines().all(..)` is vacuously true on empty text.
#[test]
fn blank_chunk_is_text_not_list() {
    let chunks = TileSplit::new(SplitConfig::default()).split("   \n\n  ");
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].chunk_type, ChunkType::Text);
}

/// The chunk-type rules are a keyword heuristic: prose mentioning a code
/// keyword is labelled `Code` (documented, pinned so it is not mistaken
/// for a parser).
#[test]
fn chunk_type_is_keyword_heuristic() {
    let t = TileSplit::new(SplitConfig::default());
    assert_eq!(
        t.split("Every class matters.")[0].chunk_type,
        ChunkType::Code
    );
    assert_eq!(t.split("- a\n- b")[0].chunk_type, ChunkType::List);
    assert_eq!(t.split("one\ntwo\nthree")[0].chunk_type, ChunkType::Text);
}

/// Hand example from the README: limit 16 bytes, sentences of 9 bytes.
#[test]
fn readme_hand_example() {
    let text = "Aa bb cc. Dd ee ff. Gg hh ii. ";
    let chunks = TileSplit::new(cfg(16, 0)).split(text);
    let parts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(parts, vec!["Aa bb cc. ", "Dd ee ff. ", "Gg hh ii. "]);
    assert_eq!(chunks[1].start_char, 10);
    assert_eq!(chunks[1].token_estimate, 10);
}

/// Overlap: each later chunk starts before the previous end, by at most
/// `min(overlap, limit / 2)` bytes, and the limit still holds.
#[test]
fn overlap_bounds() {
    let text = "word ".repeat(200);
    for (max, ov) in [(20, 5), (20, 50), (64, 16)] {
        let chunks = TileSplit::new(cfg(max, ov)).split(&text);
        let cap = ov.min(max / 2);
        for w in chunks.windows(2) {
            assert!(w[1].start_char < w[0].end_char || cap == 0);
            assert!(w[0].end_char - w[1].start_char <= cap, "max={max} ov={ov}");
        }
        assert!(chunks.iter().all(|c| c.text.len() <= max));
    }
}

/// Without overlap, chunks join back into the input exactly, for every
/// method, including multi-byte text.
#[test]
fn no_overlap_round_trip() {
    let text = "Größe ändern. 😀 Emoji line.\n\n# Heading\nfn f() { 1 }\n".repeat(9);
    let t = TileSplit::new(cfg(24, 0));
    for chunks in [t.split(&text), t.split_n(&text, 4), t.split_code(&text)] {
        let joined: String = chunks.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(joined, text);
        assert!(chunks.iter().all(|c| c.text.len() <= 24));
    }
}

#[test]
fn split_by_drops_delimiters_and_records_them() {
    let t = TileSplit::new(SplitConfig::default());
    let chunks = t.split_by("a|bb||ccc", "|");
    let parts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(parts, vec!["a", "bb", "ccc"]);
    assert!(chunks
        .iter()
        .all(|c| c.metadata.get("delimiter").map(String::as_str) == Some("|")));
    assert!(t.split("abc")[0].metadata.is_empty());
}

#[test]
fn invalid_chars_per_token_falls_back_to_four() {
    for cpt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let t = TileSplit::new(SplitConfig {
            max_tokens: 4,
            overlap_tokens: 0,
            chars_per_token: cpt,
            ..Default::default()
        });
        let chunks = t.split(&"x".repeat(40));
        assert!(chunks.iter().all(|c| c.text.len() <= 16), "cpt={cpt}");
        assert_eq!(chunks.len(), 3);
    }
}

#[test]
fn stats_counts_bytes() {
    let t = TileSplit::new(cfg(8, 0));
    let text = "ééééé"; // 10 bytes
    let chunks = t.split(text);
    let s = t.stats(text, &chunks);
    assert_eq!(s.input_chars, 10);
    assert_eq!(s.max_chunk_chars, 8);
    assert_eq!(s.chunks, 2);
}
