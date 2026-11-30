use std::collections::BTreeSet;
use std::sync::LazyLock;

use regex::Regex;

use crate::domain::{CitationItem, RetrievedChunk};

static CITATION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[([0-9]+)\]").expect("citation pattern is valid"));

/// Keeps chunks whose score is at least `threshold`; NaN scores never pass.
pub fn filter_by_threshold(chunks: Vec<RetrievedChunk>, threshold: f32) -> Vec<RetrievedChunk> {
    chunks
        .into_iter()
        .filter(|chunk| chunk.score >= threshold)
        .collect()
}

/// Maps 1-based `[n]` markers in `answer` to the retrieved chunks they cite,
/// in order of first appearance; unknown or malformed markers are ignored.
pub fn extract_citations(answer: &str, retrieved: &[RetrievedChunk]) -> Vec<CitationItem> {
    let mut seen = BTreeSet::new();
    CITATION
        .captures_iter(answer)
        .filter_map(|captures| captures[1].parse::<u32>().ok())
        .filter(|index| seen.insert(*index))
        .filter_map(|index| {
            let position = usize::try_from(index).ok()?.checked_sub(1)?;
            let chunk = retrieved.get(position)?;
            let meta = &chunk.metadata;
            Some(CitationItem {
                index,
                chunk_id: meta.chunk_id,
                kb_id: meta.kb_id.clone(),
                doc_id: meta.doc_id.clone(),
                filename: meta.filename.clone(),
                page_no: meta.page_no,
                bboxes: meta.bboxes.clone(),
                score: chunk.score,
            })
        })
        .collect()
}
