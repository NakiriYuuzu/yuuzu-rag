use std::sync::{LazyLock, OnceLock};

use jieba_rs::Jieba;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::config::SparseConfig;

static PRECISE_TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"第[0-9一二三四五六七八九十百千]+[條項款目章節]|[A-Za-z0-9]+(?:[-_/.][A-Za-z0-9]+)*",
    )
    .expect("precise token pattern is valid")
});

static CJK_RUN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]+").expect("CJK run pattern is valid")
});

static JIEBA: OnceLock<Jieba> = OnceLock::new();

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SparseVectorData {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

pub fn token_index(token: &str) -> u32 {
    crc32fast::hash(token.as_bytes())
}

#[inline]
fn is_clause_digit(c: char) -> bool {
    matches!(
        c,
        '0'..='9'
            | '一'
            | '二'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
    )
}

#[inline]
fn is_clause_suffix(c: char) -> bool {
    matches!(c, '條' | '項' | '款' | '目' | '章' | '節')
}

#[inline]
fn is_code_sep(b: u8) -> bool {
    matches!(b, b'-' | b'_' | b'/' | b'.')
}

/// Fast script check matching `[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]`
/// without invoking the regex engine on ASCII or common CJK text.
#[inline]
fn is_cjk_script(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x1100 {
        return false;
    }
    if matches!(
        cp,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x3041..=0x3096
            | 0x309D..=0x309F
            | 0x30A1..=0x30FA
            | 0x30FD..=0x30FF
            | 0xAC00..=0xD7A3
            | 0x1100..=0x11FF
            | 0x3131..=0x318E
            | 0xF900..=0xFA6D
            | 0xFA70..=0xFAD9
            | 0xFF66..=0xFF6F
            | 0xFF71..=0xFF9D
            | 0x20000..=0x2A6DF
    ) {
        return true;
    }
    // Rare compatibility/extension blocks delegate to the authoritative regex
    // so every single Unicode scalar value matches `CJK_RUN` identically.
    let mut buf = [0u8; 4];
    CJK_RUN.is_match(c.encode_utf8(&mut buf))
}

#[inline]
fn hash_ascii_lowercase(bytes: &[u8]) -> u32 {
    if bytes.len() <= 64 {
        let mut stack = [0u8; 64];
        for (dst, &src) in stack[..bytes.len()].iter_mut().zip(bytes) {
            *dst = src.to_ascii_lowercase();
        }
        crc32fast::hash(&stack[..bytes.len()])
    } else {
        let mut hasher = crc32fast::Hasher::new();
        let mut chunk = [0u8; 64];
        for slice in bytes.chunks(64) {
            for (dst, &src) in chunk[..slice.len()].iter_mut().zip(slice) {
                *dst = src.to_ascii_lowercase();
            }
            hasher.update(&chunk[..slice.len()]);
        }
        hasher.finalize()
    }
}

#[inline]
fn emit_cjk_ngram_hashes(segment: &str, hashes: &mut Vec<u32>) {
    let mut prev: Option<char> = None;
    let mut run_len: usize = 0;
    let mut buf = [0u8; 8];
    for c in segment.chars() {
        if is_cjk_script(c) {
            if let Some(p) = prev {
                let n1 = p.encode_utf8(&mut buf[..4]).len();
                let n2 = c.encode_utf8(&mut buf[n1..n1 + 4]).len();
                hashes.push(crc32fast::hash(&buf[..n1 + n2]));
            }
            prev = Some(c);
            run_len += 1;
        } else {
            if run_len == 1
                && let Some(p) = prev
            {
                let n1 = p.encode_utf8(&mut buf[..4]).len();
                hashes.push(crc32fast::hash(&buf[..n1]));
            }
            prev = None;
            run_len = 0;
        }
    }
    if run_len == 1
        && let Some(p) = prev
    {
        let n1 = p.encode_utf8(&mut buf[..4]).len();
        hashes.push(crc32fast::hash(&buf[..n1]));
    }
}

/// If `text[pos..]` starts with `第[0-9一二三四五六七八九十百千]+[條項款目章節]`,
/// returns the end byte offset of the clause match.
#[inline]
fn match_clause_at(text: &str, pos: usize) -> Option<usize> {
    let rest = &text[pos..];
    let mut chars = rest.char_indices();
    let (_, first) = chars.next()?;
    if first != '第' {
        return None;
    }
    let mut digits = 0usize;
    for (rel, c) in chars {
        if is_clause_digit(c) {
            digits += 1;
        } else if digits > 0 && is_clause_suffix(c) {
            return Some(pos + rel + c.len_utf8());
        } else {
            return None;
        }
    }
    None
}

/// Matches `[A-Za-z0-9]+(?:[-_/.][A-Za-z0-9]+)*` starting at `pos` (known ASCII alnum).
#[inline]
fn match_ascii_code_at(bytes: &[u8], pos: usize) -> usize {
    let len = bytes.len();
    let mut end = pos + 1;
    while end < len {
        if bytes[end].is_ascii_alphanumeric() {
            end += 1;
        } else if is_code_sep(bytes[end]) && end + 1 < len && bytes[end + 1].is_ascii_alphanumeric()
        {
            end += 2;
        } else {
            break;
        }
    }
    end
}

fn emit_ascii_code_hashes(slice: &[u8], hashes: &mut Vec<u32>) {
    let mut part_start = 0usize;
    let mut parts = 0usize;
    for (idx, &b) in slice.iter().enumerate() {
        if is_code_sep(b) {
            hashes.push(hash_ascii_lowercase(&slice[part_start..idx]));
            part_start = idx + 1;
            parts += 1;
        }
    }
    hashes.push(hash_ascii_lowercase(&slice[part_start..]));
    if parts > 0 {
        hashes.push(hash_ascii_lowercase(slice));
    }
}

fn collapse_sorted_hashes(mut hashes: Vec<u32>) -> SparseVectorData {
    if hashes.is_empty() {
        return SparseVectorData::default();
    }
    hashes.sort_unstable();
    let mut indices = Vec::with_capacity(hashes.len());
    let mut values = Vec::with_capacity(hashes.len());
    let mut current = hashes[0];
    let mut count = 1u32;
    for &h in &hashes[1..] {
        if h == current {
            count += 1;
        } else {
            indices.push(current);
            values.push(1.0 + (count as f32).ln());
            current = h;
            count = 1;
        }
    }
    indices.push(current);
    values.push(1.0 + (count as f32).ln());
    SparseVectorData { indices, values }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CjkSparseEmbedder {
    mode: SparseConfig,
}

impl CjkSparseEmbedder {
    pub fn new(mode: SparseConfig) -> Self {
        Self { mode }
    }

    pub fn kind(&self) -> &'static str {
        match self.mode {
            SparseConfig::CjkNgram => "cjk_ngram",
            SparseConfig::CjkJieba => "cjk_jieba",
        }
    }

    pub(crate) fn is_fast_inline(&self) -> bool {
        matches!(self.mode, SparseConfig::CjkNgram)
    }

    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut rest_start = 0;
        for found in PRECISE_TOKEN.find_iter(text) {
            self.push_cjk_runs(&text[rest_start..found.start()], &mut tokens);
            rest_start = found.end();
            let token = found.as_str().to_lowercase();
            if token.starts_with('第') {
                tokens.push(token);
                continue;
            }
            let parts: Vec<&str> = token.split(['-', '_', '/', '.']).collect();
            let compound = parts.len() > 1;
            if compound {
                tokens.push(token.clone());
            }
            tokens.extend(parts.into_iter().map(str::to_owned));
        }
        self.push_cjk_runs(&text[rest_start..], &mut tokens);
        tokens
    }

    pub fn embed(&self, text: &str) -> SparseVectorData {
        if text.is_empty() {
            return SparseVectorData::default();
        }
        let mut hashes = Vec::with_capacity((text.len() / 2).max(8));
        match self.mode {
            SparseConfig::CjkNgram => self.embed_ngram_hashes(text, &mut hashes),
            SparseConfig::CjkJieba => {
                for token in self.tokenize(text) {
                    hashes.push(token_index(&token));
                }
            }
        }
        collapse_sorted_hashes(hashes)
    }

    fn embed_ngram_hashes(&self, text: &str, hashes: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut pos = 0usize;
        let mut gap_start = 0usize;
        // '第' in UTF-8 is [0xE7, 0xAC, 0xAC].
        while pos < len {
            let b = bytes[pos];
            if b.is_ascii_alphanumeric() {
                if gap_start < pos {
                    emit_cjk_ngram_hashes(&text[gap_start..pos], hashes);
                }
                let end = match_ascii_code_at(bytes, pos);
                emit_ascii_code_hashes(&bytes[pos..end], hashes);
                pos = end;
                gap_start = end;
            } else if b == 0xE7 && pos + 2 < len && bytes[pos + 1] == 0xAC && bytes[pos + 2] == 0xAC
            {
                if let Some(end) = match_clause_at(text, pos) {
                    if gap_start < pos {
                        emit_cjk_ngram_hashes(&text[gap_start..pos], hashes);
                    }
                    hashes.push(crc32fast::hash(&bytes[pos..end]));
                    pos = end;
                    gap_start = end;
                } else {
                    pos += 3;
                }
            } else {
                pos += 1;
            }
        }
        if gap_start < len {
            emit_cjk_ngram_hashes(&text[gap_start..len], hashes);
        }
    }

    fn push_cjk_runs(&self, segment: &str, tokens: &mut Vec<String>) {
        for run in CJK_RUN.find_iter(segment) {
            match self.mode {
                SparseConfig::CjkNgram => push_bigrams(run.as_str(), tokens),
                SparseConfig::CjkJieba => {
                    let jieba = JIEBA.get_or_init(Jieba::new);
                    tokens.extend(
                        jieba
                            .cut_for_search(run.as_str(), true)
                            .into_iter()
                            .map(|token| token.word.trim())
                            .filter(|word| word.chars().any(char::is_alphanumeric))
                            .map(str::to_lowercase),
                    );
                }
            }
        }
    }
}

fn push_bigrams(run: &str, tokens: &mut Vec<String>) {
    let chars: Vec<char> = run.chars().collect();
    if chars.len() == 1 {
        tokens.push(chars[0].to_string());
        return;
    }
    tokens.extend(chars.windows(2).map(|pair| pair.iter().collect::<String>()));
}
