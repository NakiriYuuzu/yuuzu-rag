use std::collections::HashMap;
use std::io::Cursor;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use url::Url;
use uuid::Uuid;

use yuuzu_rag::AppError;
use yuuzu_rag::config::{
    DoclingOcrEngine, DoclingServeConfig, DoclingTableMode, ResilienceConfig, SparseConfig,
};
use yuuzu_rag::domain::{AclGroups, BBox, ChunkMetadata, RetrievedChunk};
use yuuzu_rag::filters::{extract_citations, filter_by_threshold};
use yuuzu_rag::parser::docling::DoclingServeParser;
use yuuzu_rag::parser::native::NativeParser;
use yuuzu_rag::parser::{
    DocIdMode, DocumentParser, EnrichRequest, NAMESPACE_YUUZU_CHUNK, NAMESPACE_YUUZU_DOC,
    RawParsedChunk, enrich_chunks, split_oversized,
};
use yuuzu_rag::sparse::{CjkSparseEmbedder, token_index};

// ---------------------------------------------------------------- sparse

fn ngram() -> CjkSparseEmbedder {
    CjkSparseEmbedder::new(SparseConfig::CjkNgram)
}

fn jieba() -> CjkSparseEmbedder {
    CjkSparseEmbedder::new(SparseConfig::CjkJieba)
}

fn has(tokens: &[String], token: &str) -> bool {
    tokens.iter().any(|t| t == token)
}

#[test]
fn ngram_keeps_codes_clauses_and_emits_cjk_bigrams() {
    let tokens = ngram().tokenize("依 RMA-2026 申請保固條款第14條，型號 ISO-9001/B.2");
    for expected in [
        "rma-2026",
        "rma",
        "2026",
        "第14條",
        "iso-9001/b.2",
        "iso",
        "9001",
        "b",
        "2",
    ] {
        assert!(has(&tokens, expected), "missing {expected} in {tokens:?}");
    }
    for expected in ["申請", "請保", "保固", "固條", "條款", "型號", "依"] {
        assert!(has(&tokens, expected), "missing {expected} in {tokens:?}");
    }
    assert!(
        !has(&tokens, "14"),
        "clause number must stay inside 第14條: {tokens:?}"
    );
    assert!(
        !has(&tokens, "RMA-2026"),
        "codes are lowercased: {tokens:?}"
    );
    assert!(
        !has(&tokens, "款第"),
        "clause characters are not re-bigrammed: {tokens:?}"
    );
}

#[test]
fn ngram_single_cjk_character_is_a_unigram() {
    assert_eq!(ngram().tokenize("A 料 B"), vec!["a", "料", "b"]);
    assert_eq!(ngram().tokenize("第三章"), vec!["第三章"]);
}

#[test]
fn jieba_mode_segments_cjk_and_keeps_codes_and_clauses() {
    let tokens = jieba().tokenize("小明硕士毕业于中国科学院计算所，RMA-2026 依第十四條辦理");
    for expected in [
        "中国科学院",
        "科学院",
        "计算所",
        "rma-2026",
        "rma",
        "2026",
        "第十四條",
    ] {
        assert!(has(&tokens, expected), "missing {expected} in {tokens:?}");
    }
    assert!(
        tokens.iter().all(|t| !t.trim().is_empty() && t != "，"),
        "{tokens:?}"
    );
}

#[test]
fn sparse_buckets_are_deterministic_crc32_and_case_insensitive() {
    for embedder in [ngram(), jieba()] {
        let doc = embedder.embed("保固條款適用 RMA-2026 第14條");
        let query = embedder.embed("請查 rma-2026 的第14條");
        let code = token_index("rma-2026");
        assert_eq!(code, crc32fast::hash(b"rma-2026"));
        let clause = token_index("第14條");
        for bucket in [code, clause] {
            assert!(
                doc.indices.contains(&bucket),
                "{:?} doc lacks {bucket}",
                embedder.kind()
            );
            assert!(
                query.indices.contains(&bucket),
                "{:?} query lacks {bucket}",
                embedder.kind()
            );
        }
        assert_eq!(embedder.embed("RMA-2026"), embedder.embed("rma-2026"));
        assert_eq!(doc, embedder.embed("保固條款適用 RMA-2026 第14條"));
    }
}

#[test]
fn sparse_indices_sorted_deduplicated_with_log_tf_weights() {
    for embedder in [ngram(), jieba()] {
        let vector = embedder.embed("RMA rma Rma 保固 SKU-9");
        assert_eq!(vector.indices.len(), vector.values.len());
        assert!(vector.indices.windows(2).all(|w| w[0] < w[1]), "{vector:?}");
        let weight = |token: &str| {
            let bucket = token_index(token);
            let position = vector
                .indices
                .iter()
                .position(|i| *i == bucket)
                .expect(token);
            vector.values[position]
        };
        assert!((weight("rma") - (1.0 + 3f32.ln())).abs() < 1e-6);
        assert!((weight("sku-9") - 1.0).abs() < 1e-6);
    }
    let bigram = ngram().embed("保固 保固 條款");
    let position = bigram
        .indices
        .iter()
        .position(|i| *i == token_index("保固"))
        .unwrap();
    assert!((bigram.values[position] - (1.0 + 2f32.ln())).abs() < 1e-6);
    let empty = ngram().embed(" ，。！ ");
    assert!(empty.indices.is_empty() && empty.values.is_empty());
}

// ---------------------------------------------------------------- enrich

fn bbox(page_no: u32, l: f32) -> BBox {
    BBox {
        page_no,
        l,
        t: 700.0,
        r: l + 100.0,
        b: 680.0,
        coord_origin: "BOTTOMLEFT".to_owned(),
    }
}

fn raw(text: &str, page_no: Option<u32>, headings: &[&str], bboxes: Vec<BBox>) -> RawParsedChunk {
    RawParsedChunk {
        text: text.to_owned(),
        page_no,
        headings: headings.iter().map(|h| (*h).to_owned()).collect(),
        bboxes,
    }
}

const ABC_SHA256: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

fn sample_raw() -> Vec<RawParsedChunk> {
    vec![
        raw("  \n\t ", Some(1), &["總則"], vec![]),
        raw(
            "保固期為一年。",
            Some(9),
            &["第一章 總則", "第14條 保固"],
            vec![bbox(3, 10.0), bbox(2, 20.0)],
        ),
        raw(
            "[章節: 附錄 > 表單]\n已有前綴",
            None,
            &["附錄", "表單"],
            vec![],
        ),
        raw("無頁碼也無座標", None, &[], vec![]),
        raw("只有頁碼", Some(4), &[], vec![]),
    ]
}

#[test]
fn enrich_prefixes_headings_takes_min_page_and_derives_uuid5_ids() {
    let groups = AclGroups::new(["hr", "sales"]).unwrap();
    let filename = "保固條款_2026版.pdf";
    let request = EnrichRequest {
        kb_id: "kb-保固",
        filename,
        file_bytes: b"abc",
        acl_groups: &groups,
        template_type: "warranty",
        effective_date: Some("2026-01-01"),
        mode: DocIdMode::Replace,
    };
    let document = enrich_chunks(sample_raw(), &request).expect("enrich");

    assert_eq!(document.source_hash, ABC_SHA256);
    let expected_doc = Uuid::new_v5(
        &NAMESPACE_YUUZU_DOC,
        format!(
            "replace:{}:kb-保固:{}:{filename}:{ABC_SHA256}",
            "kb-保固".len(),
            filename.len()
        )
        .as_bytes(),
    )
    .to_string();
    assert_eq!(document.doc_id, expected_doc);
    assert_eq!(document.chunks.len(), 4, "blank chunk must be skipped");

    let contents: Vec<&str> = document.chunks.iter().map(|c| c.content.as_str()).collect();
    assert_eq!(
        contents,
        vec![
            "[章節: 第一章 總則 > 第14條 保固]\n保固期為一年。",
            "[章節: 附錄 > 表單]\n已有前綴",
            "無頁碼也無座標",
            "只有頁碼",
        ]
    );

    let pages: Vec<Option<u32>> = document.chunks.iter().map(|c| c.metadata.page_no).collect();
    assert_eq!(pages, vec![Some(2), None, None, Some(4)]);

    for (index, chunk) in document.chunks.iter().enumerate() {
        let meta: &ChunkMetadata = &chunk.metadata;
        assert_eq!(meta.chunk_index, index as u32);
        assert_eq!(
            meta.chunk_id,
            Uuid::new_v5(
                &NAMESPACE_YUUZU_CHUNK,
                format!("kb-保固:{expected_doc}:{index}").as_bytes()
            )
        );
        assert_eq!(meta.kb_id, "kb-保固");
        assert_eq!(meta.doc_id, expected_doc);
        assert_eq!(meta.filename, filename);
        assert_eq!(meta.source_hash, ABC_SHA256);
        assert_eq!(meta.acl_groups, vec!["hr", "sales"]);
        assert_eq!(meta.template_type, "warranty");
        assert_eq!(meta.effective_date.as_deref(), Some("2026-01-01"));
        assert!(meta.enabled);
    }
    let first = &document.chunks[0].metadata;
    assert_eq!(first.headings, vec!["第一章 總則", "第14條 保固"]);
    assert_eq!(first.bboxes, vec![bbox(3, 10.0), bbox(2, 20.0)]);
    assert!(document.chunks[2].metadata.headings.is_empty());
    assert!(document.chunks[2].metadata.bboxes.is_empty());

    let again = enrich_chunks(sample_raw(), &request).unwrap();
    assert_eq!(again, document, "enrichment must be deterministic");
}

#[test]
fn enrich_versioned_mode_salts_doc_id_and_all_blank_yields_no_chunks() {
    let groups = AclGroups::new(["hr"]).unwrap();
    let base = EnrichRequest {
        kb_id: "kb1",
        filename: "a.md",
        file_bytes: b"abc",
        acl_groups: &groups,
        template_type: "general",
        effective_date: None,
        mode: DocIdMode::Replace,
    };
    let upload_a = Uuid::from_u128(1);
    let upload_b = Uuid::from_u128(2);
    let replace = enrich_chunks(sample_raw(), &base).unwrap();
    let version_a = enrich_chunks(
        sample_raw(),
        &EnrichRequest {
            mode: DocIdMode::Versioned {
                upload_id: upload_a,
            },
            ..base
        },
    )
    .unwrap();
    let version_b = enrich_chunks(
        sample_raw(),
        &EnrichRequest {
            mode: DocIdMode::Versioned {
                upload_id: upload_b,
            },
            ..base
        },
    )
    .unwrap();
    assert_eq!(
        version_a.doc_id,
        Uuid::new_v5(
            &NAMESPACE_YUUZU_DOC,
            format!(
                "versioned:{}:kb1:{}:a.md:{ABC_SHA256}:{upload_a}",
                "kb1".len(),
                "a.md".len()
            )
            .as_bytes()
        )
        .to_string()
    );
    assert_ne!(version_a.doc_id, version_b.doc_id);
    assert_ne!(version_a.doc_id, replace.doc_id);
    assert_ne!(
        version_a.chunks[0].metadata.chunk_id,
        replace.chunks[0].metadata.chunk_id
    );

    let blank = enrich_chunks(
        vec![
            raw(" ", None, &[], vec![]),
            raw("\n", Some(1), &["x"], vec![]),
        ],
        &base,
    )
    .unwrap();
    assert!(blank.chunks.is_empty());
    assert_eq!(blank.source_hash, ABC_SHA256);
}

// ---------------------------------------------------------------- splitting

#[test]
fn split_respects_limit_overlaps_and_keeps_provenance() {
    let sentences: Vec<String> = (0..12)
        .map(|i| format!("第{i:02}句保固說明內容。"))
        .collect();
    let text = sentences.concat();
    let source = raw(
        &text,
        Some(3),
        &["章", "節"],
        vec![bbox(3, 1.0), bbox(4, 2.0)],
    );
    let pieces = split_oversized(vec![source.clone()], 40, 12);
    assert!(pieces.len() > 1, "{pieces:?}");
    for piece in &pieces {
        assert!(piece.text.chars().count() <= 40, "{}", piece.text);
        assert_eq!(piece.headings, source.headings);
        assert_eq!(piece.page_no, Some(3));
        assert_eq!(piece.bboxes, source.bboxes);
    }
    for sentence in &sentences {
        assert!(
            pieces.iter().any(|p| p.text.contains(sentence.as_str())),
            "lost {sentence}"
        );
    }
    for pair in pieces.windows(2) {
        let last = sentences
            .iter()
            .find(|s| pair[0].text.ends_with(s.as_str()))
            .expect("pieces end on a sentence boundary");
        assert!(
            pair[1].text.starts_with(last.as_str()),
            "no overlap between {pair:?}"
        );
    }
    let small = raw("短文。", None, &[], vec![]);
    assert_eq!(split_oversized(vec![small.clone()], 40, 12), vec![small]);
}

#[test]
fn split_never_cuts_inside_a_markdown_table_row() {
    let mut rows = vec!["| 料號 | 說明 |".to_owned(), "| --- | --- |".to_owned()];
    rows.extend((0..15).map(|i| format!("| RMA-{i:04} | 第{i}項更換零件說明 |")));
    let text = format!("前言段落。\n\n{}\n\n結語段落。", rows.join("\n"));
    let pieces = split_oversized(vec![raw(&text, None, &[], vec![])], 70, 20);
    assert!(pieces.len() > 2);
    for piece in &pieces {
        for line in piece.text.lines().filter(|l| l.starts_with('|')) {
            assert!(rows.iter().any(|r| r == line), "split inside row: {line:?}");
        }
    }
    for row in &rows[2..] {
        assert!(
            pieces.iter().any(|p| p.text.lines().any(|l| l == row)),
            "lost {row}"
        );
    }
}

// ---------------------------------------------------------------- native parser

fn native() -> NativeParser {
    NativeParser::new(1200, 150)
}

const MARKDOWN: &str = "# 保固政策\n\n總則說明。\n\n## 第14條 退換貨\n\n| 料號 | 數量 |\n| --- | --- |\n| RMA-2026 | 3 |\n\n退貨須附 RMA 單號。\n\n```\n# 這不是標題\n```\n\n# 附錄\n\n聯絡方式。\n";

#[tokio::test]
async fn native_markdown_tracks_heading_hierarchy_and_keeps_tables() {
    let parser = native();
    assert_eq!(parser.kind(), "native");
    let chunks = parser
        .parse("保固手冊.MD", MARKDOWN.as_bytes())
        .await
        .unwrap();
    let headings: Vec<Vec<String>> = chunks.iter().map(|c| c.headings.clone()).collect();
    assert_eq!(
        headings,
        vec![
            vec!["保固政策".to_owned()],
            vec!["保固政策".to_owned(), "第14條 退換貨".to_owned()],
            vec!["附錄".to_owned()],
        ]
    );
    assert_eq!(chunks[0].text, "總則說明。");
    assert!(
        chunks[1]
            .text
            .contains("| 料號 | 數量 |\n| --- | --- |\n| RMA-2026 | 3 |")
    );
    assert!(chunks[1].text.contains("退貨須附 RMA 單號。"));
    assert!(chunks[1].text.contains("# 這不是標題"));
    assert_eq!(chunks[2].text, "聯絡方式。");
    assert!(
        chunks
            .iter()
            .all(|c| c.page_no.is_none() && c.bboxes.is_empty())
    );

    let txt = parser
        .parse("說明.txt", "第一段。\n\n第二段。".as_bytes())
        .await
        .unwrap();
    assert_eq!(txt.len(), 1);
    assert!(txt[0].headings.is_empty());
    assert_eq!(txt[0].text, "第一段。\n\n第二段。");
}

fn build_docx() -> Vec<u8> {
    use docx_rs::{Docx, Paragraph, Run, Table, TableCell, TableRow};
    let para = |text: &str| Paragraph::new().add_run(Run::new().add_text(text));
    let cell = |text: &str| TableCell::new().add_paragraph(para(text));
    let mut buffer = Cursor::new(Vec::new());
    Docx::new()
        .add_paragraph(para("產品保固").style("Heading1"))
        .add_paragraph(para("本產品保固一年。"))
        .add_paragraph(para("第14條 退換貨").style("Heading2"))
        .add_table(Table::new(vec![
            TableRow::new(vec![cell("料號"), cell("數量")]),
            TableRow::new(vec![cell("RMA-2026"), cell("3")]),
        ]))
        .add_paragraph(para("退貨須附單號。"))
        .add_paragraph(para("附錄").style("Heading1"))
        .add_paragraph(para("聯絡客服。"))
        .build()
        .pack(&mut buffer)
        .expect("pack docx");
    buffer.into_inner()
}

#[tokio::test]
async fn native_docx_extracts_heading_styles_paragraphs_and_tables() {
    let chunks = native()
        .parse("產品手冊.DOCX", &build_docx())
        .await
        .unwrap();
    assert_eq!(chunks.len(), 3, "{chunks:#?}");
    assert_eq!(chunks[0].headings, vec!["產品保固"]);
    assert_eq!(chunks[0].text, "本產品保固一年。");
    assert_eq!(chunks[1].headings, vec!["產品保固", "第14條 退換貨"]);
    assert!(
        chunks[1]
            .text
            .contains("| 料號 | 數量 |\n| --- | --- |\n| RMA-2026 | 3 |"),
        "{}",
        chunks[1].text
    );
    assert!(chunks[1].text.contains("退貨須附單號。"));
    assert_eq!(chunks[2].headings, vec!["附錄"]);
    assert!(
        chunks
            .iter()
            .all(|c| c.page_no.is_none() && c.bboxes.is_empty())
    );
}

pub fn utf16_hex(c: char) -> String {
    let mut buf = [0u16; 2];
    c.encode_utf16(&mut buf)
        .iter()
        .map(|u| format!("{u:04X}"))
        .collect()
}

/// Hand-assembled digital PDF: Helvetica text, a Type0/Identity-H CJK font
/// decoded only through its ToUnicode CMap, a ruled table and two pages.
pub fn build_pdf(cjk: &str) -> Vec<u8> {
    let cjk_chars: Vec<char> = cjk.chars().collect();
    let cjk_hex: String = (1..=cjk_chars.len())
        .map(|cid| format!("{cid:04X}"))
        .collect();
    let bfchar: String = cjk_chars
        .iter()
        .enumerate()
        .map(|(i, c)| format!("<{:04X}> <{}>\n", i + 1, utf16_hex(*c)))
        .collect();
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n{} beginbfchar\n{}endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n",
        cjk_chars.len(),
        bfchar
    );
    let mut table = String::new();
    let rows = [("Item", "Qty"), ("SKU-A", "10"), ("SKU-B", "20")];
    for (i, (a, b)) in rows.iter().enumerate() {
        let top = 600.0 - (i as f32) * 24.0;
        let _ = top;
        table.push_str(&format!(
            "BT /F1 11 Tf 78 {} Td ({a}) Tj ET BT /F1 11 Tf 198 {} Td ({b}) Tj ET\n",
            top - 17.0,
            top - 17.0
        ));
    }
    let page1 = format!(
        "BT /F1 20 Tf 72 780 Td (Warranty Policy) Tj ET\nBT /F1 11 Tf 72 740 Td (RMA-2026 replacement within 30 days.) Tj ET\nBT /F2 12 Tf 72 700 Td <{cjk_hex}> Tj ET\n0.5 w\n72 528 240 72 re S\n72 576 m 312 576 l S\n72 552 m 312 552 l S\n192 528 m 192 600 l S\n{table}"
    );
    let page2 = "BT /F1 20 Tf 72 780 Td (Return Process) Tj ET\nBT /F1 11 Tf 72 740 Td (Ship the unit back with the RMA number.) Tj ET\n".to_owned();
    let fonts = "/Font << /F1 5 0 R /F2 6 0 R >>";
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_owned(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << {fonts} >> /Contents 10 0 R >>"),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << {fonts} >> /Contents 11 0 R >>"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_owned(),
        "<< /Type /Font /Subtype /Type0 /BaseFont /MingLiU /Encoding /Identity-H /DescendantFonts [7 0 R] /ToUnicode 9 0 R >>".to_owned(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /MingLiU /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor 8 0 R /DW 1000 /CIDToGIDMap /Identity >>".to_owned(),
        "<< /Type /FontDescriptor /FontName /MingLiU /Flags 4 /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 >>".to_owned(),
        format!("<< /Length {} >>\nstream\n{}endstream", cmap.len(), cmap),
        format!("<< /Length {} >>\nstream\n{}endstream", page1.len(), page1),
        format!("<< /Length {} >>\nstream\n{}endstream", page2.len(), page2),
    ];
    let mut out = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
    }
    let xref_at = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[tokio::test]
async fn native_pdf_extracts_cjk_text_tables_headings_and_real_bboxes() {
    let chunks = native()
        .parse("保固條款.PDF", &build_pdf("保固條款第14條"))
        .await
        .unwrap();
    let page1: Vec<&RawParsedChunk> = chunks.iter().filter(|c| c.page_no == Some(1)).collect();
    let page2: Vec<&RawParsedChunk> = chunks.iter().filter(|c| c.page_no == Some(2)).collect();
    assert!(!page1.is_empty() && !page2.is_empty(), "{chunks:#?}");
    let text1: String = page1
        .iter()
        .map(|c| c.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text1.contains("RMA-2026 replacement within 30 days."),
        "{text1}"
    );
    assert!(text1.contains("保固條款第14條"), "{text1}");
    assert!(
        text1.contains("| Item | Qty |\n| --- | --- |\n| SKU-A | 10 |\n| SKU-B | 20 |"),
        "{text1}"
    );
    assert!(
        !text1.contains("Warranty Policy"),
        "heading goes to headings, not body: {text1}"
    );
    assert!(page1.iter().all(|c| c.headings == vec!["Warranty Policy"]));
    assert!(page2.iter().all(|c| c.headings == vec!["Return Process"]));
    assert!(
        page2
            .iter()
            .any(|c| c.text.contains("Ship the unit back with the RMA number."))
    );

    let boxes: Vec<&BBox> = chunks.iter().flat_map(|c| c.bboxes.iter()).collect();
    assert!(
        boxes
            .iter()
            .all(|b| b.coord_origin == "BOTTOMLEFT" && b.l < b.r && b.b < b.t)
    );
    for chunk in &chunks {
        assert!(!chunk.bboxes.is_empty());
        assert!(
            chunk
                .bboxes
                .iter()
                .all(|b| Some(b.page_no) == chunk.page_no)
        );
    }
    let near = |a: f32, b: f32| (a - b).abs() < 1.5;
    assert!(
        boxes
            .iter()
            .any(|b| b.page_no == 1 && near(b.l, 72.0) && near(b.b, 740.0)),
        "RMA line bbox missing: {boxes:?}"
    );
    assert!(
        boxes.iter().any(|b| b.page_no == 1
            && near(b.l, 72.0)
            && near(b.b, 528.0)
            && near(b.r, 312.0)
            && near(b.t, 600.0)),
        "table bbox missing: {boxes:?}"
    );
}

#[tokio::test]
async fn native_rejects_unsupported_and_corrupt_files_with_typed_errors() {
    let parser = native();
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("惡意程式.exe", b"MZ".to_vec()),
        ("沒有副檔名", b"hello".to_vec()),
        ("壞掉.pdf", b"not a pdf at all".to_vec()),
        ("壞掉.docx", b"PK\x03\x04 broken".to_vec()),
        ("亂碼.txt", vec![0xff, 0xfe, 0xfd]),
    ];
    for (name, bytes) in cases {
        match parser.parse(name, &bytes).await {
            Err(AppError::BadRequest(message)) => assert!(!message.is_empty()),
            other => panic!("{name}: expected BadRequest, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------- docling

#[derive(Debug, Clone)]
struct Recorded {
    path: String,
    headers: HashMap<String, String>,
    body: String,
}

type Handler = Arc<dyn Fn(usize) -> (u16, String) + Send + Sync>;

async fn mock_server(handler: Handler) -> (Url, Arc<Mutex<Vec<Recorded>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&recorded);
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(serve_one(stream, Arc::clone(&handler), Arc::clone(&log)));
        }
    });
    (url, recorded)
}

async fn serve_one(mut stream: TcpStream, handler: Handler, log: Arc<Mutex<Vec<Recorded>>>) {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        let read = stream.read(&mut chunk).await.unwrap();
        if read == 0 {
            return;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(position) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
            break position + 4;
        }
    };
    let head = String::from_utf8_lossy(&buffer[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let path = lines.next().unwrap().split(' ').nth(1).unwrap().to_owned();
    let headers: HashMap<String, String> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned()))
        .collect();
    let length: usize = headers["content-length"].parse().unwrap();
    while buffer.len() < header_end + length {
        let read = stream.read(&mut chunk).await.unwrap();
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    let body = String::from_utf8_lossy(&buffer[header_end..header_end + length]).to_string();
    let index = {
        let mut all = log.lock().unwrap();
        all.push(Recorded {
            path,
            headers,
            body,
        });
        all.len() - 1
    };
    let (status, payload) = handler(index);
    let response = format!(
        "HTTP/1.1 {status} MOCK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(response.as_bytes()).await.unwrap();
    stream.shutdown().await.ok();
}

fn prov(page_no: u32, l: f32, t: f32, r: f32, b: f32) -> serde_json::Value {
    serde_json::json!([{
        "page_no": page_no,
        "bbox": {"l": l, "t": t, "r": r, "b": b, "coord_origin": "BOTTOMLEFT"},
        "charspan": [0, 10]
    }])
}

fn docling_response() -> String {
    let cell = |text: &str, row: u32, col: u32, header: bool| {
        serde_json::json!({
            "bbox": {"l": 80.0, "t": 600.0, "r": 200.0, "b": 580.0, "coord_origin": "BOTTOMLEFT"},
            "row_span": 1, "col_span": 1,
            "start_row_offset_idx": row, "end_row_offset_idx": row + 1,
            "start_col_offset_idx": col, "end_col_offset_idx": col + 1,
            "text": text, "column_header": header, "row_header": false, "row_section": false
        })
    };
    let document = serde_json::json!({
        "schema_name": "DoclingDocument",
        "version": "1.5.0",
        "name": "保固手冊",
        "origin": {"mimetype": "application/pdf", "binary_hash": 42, "filename": "保固手冊.pdf"},
        "furniture": {"self_ref": "#/furniture", "children": [{"$ref": "#/texts/5"}], "content_layer": "furniture", "name": "_root_", "label": "unspecified"},
        "body": {
            "self_ref": "#/body",
            "children": [
                {"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}, {"$ref": "#/texts/2"},
                {"$ref": "#/tables/0"}, {"$ref": "#/groups/0"}, {"$ref": "#/texts/4"},
                {"$ref": "#/texts/6"}, {"$ref": "#/pictures/0"}
            ],
            "content_layer": "body", "name": "_root_", "label": "unspecified"
        },
        "groups": [{
            "self_ref": "#/groups/0", "parent": {"$ref": "#/body"},
            "children": [{"$ref": "#/texts/3"}],
            "content_layer": "body", "name": "list", "label": "list"
        }],
        "texts": [
            {"self_ref": "#/texts/0", "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body",
             "label": "title", "prov": prov(1, 72.0, 800.0, 300.0, 780.0), "orig": "產品保固手冊", "text": "產品保固手冊"},
            {"self_ref": "#/texts/1", "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body",
             "label": "section_header", "level": 1, "prov": prov(1, 72.0, 760.0, 250.0, 745.0), "orig": "第14條 保固範圍", "text": "第14條 保固範圍"},
            {"self_ref": "#/texts/2", "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body",
             "label": "text", "prov": prov(1, 72.5, 730.25, 420.75, 712.5), "orig": "本產品自購買日起保固一年。", "text": "本產品自購買日起保固一年。"},
            {"self_ref": "#/texts/3", "parent": {"$ref": "#/groups/0"}, "children": [], "content_layer": "body",
             "label": "list_item", "enumerated": false, "marker": "-", "prov": prov(2, 90.0, 790.0, 400.0, 775.0), "orig": "RMA-2026 需附發票。", "text": "RMA-2026 需附發票。"},
            {"self_ref": "#/texts/4", "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body",
             "label": "section_header", "level": 1, "prov": prov(2, 72.0, 760.0, 250.0, 745.0), "orig": "第15條 例外", "text": "第15條 例外"},
            {"self_ref": "#/texts/5", "parent": {"$ref": "#/furniture"}, "children": [], "content_layer": "furniture",
             "label": "page_footer", "prov": prov(1, 280.0, 30.0, 320.0, 20.0), "orig": "第 1 頁", "text": "第 1 頁"},
            {"self_ref": "#/texts/6", "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body",
             "label": "text", "prov": prov(2, 72.0, 730.0, 410.0, 712.0), "orig": "人為損壞不在保固範圍。", "text": "人為損壞不在保固範圍。"}
        ],
        "pictures": [{"self_ref": "#/pictures/0", "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body",
                      "label": "picture", "prov": prov(2, 72.0, 600.0, 300.0, 400.0), "captions": [], "references": [], "footnotes": [], "annotations": []}],
        "tables": [{
            "self_ref": "#/tables/0", "parent": {"$ref": "#/body"}, "children": [], "content_layer": "body",
            "label": "table", "prov": prov(1, 72.0, 700.0, 500.0, 600.0),
            "captions": [], "references": [], "footnotes": [],
            "data": {
                "num_rows": 2, "num_cols": 2,
                "table_cells": [
                    cell("料號", 0, 0, true), cell("保固期", 0, 1, true),
                    cell("RMA-2026", 1, 0, false), cell("12 | 個月", 1, 1, false)
                ]
            }
        }],
        "key_value_items": [], "form_items": [],
        "pages": {
            "1": {"size": {"width": 595.0, "height": 842.0}, "page_no": 1},
            "2": {"size": {"width": 595.0, "height": 842.0}, "page_no": 2}
        }
    });
    serde_json::json!({
        "document": {"filename": "保固手冊.pdf", "md_content": null, "json_content": document,
                     "html_content": null, "text_content": null, "doctags_content": null},
        "status": "success", "errors": [], "processing_time": 1.25, "timings": {}
    })
    .to_string()
}

fn docling_config(base_url: Url, engine: DoclingOcrEngine) -> DoclingServeConfig {
    DoclingServeConfig {
        base_url,
        api_key: Some("docling-secret".to_owned().into()),
        connect_timeout: Duration::from_secs(2),
        timeout: Duration::from_secs(10),
        do_ocr: true,
        ocr_engine: engine,
        ocr_lang: vec!["chi_tra".to_owned(), "eng".to_owned()],
        do_table_structure: true,
        table_mode: DoclingTableMode::Accurate,
        images_scale: None,
        hybrid_min_conf: None,
        page_batch_size: 12,
        vlm_api: None,
        max_chunk_chars: 1200,
        chunk_overlap_chars: 150,
    }
}

fn resilience(retries: u32) -> ResilienceConfig {
    ResilienceConfig {
        circuit_breaker_failure_threshold: NonZeroU32::new(5).unwrap(),
        circuit_breaker_cooldown: Duration::from_secs(30),
        http_max_retries: retries,
        http_retry_base_delay: Duration::from_millis(1),
        http_retry_max_delay: Duration::from_millis(5),
    }
}

fn form_field(body: &str, name: &str) -> Vec<String> {
    let marker = format!("name=\"{name}\"");
    body.split("\r\n--")
        .filter(|part| part.contains(&marker))
        .filter_map(|part| {
            part.split_once("\r\n\r\n")
                .map(|(_, v)| v.trim_end().to_owned())
        })
        .collect()
}

#[tokio::test]
async fn docling_parses_document_json_into_provenance_chunks() {
    let payload = docling_response();
    let (url, recorded) = mock_server(Arc::new(move |_| (200, payload.clone()))).await;
    let parser = DoclingServeParser::new(
        &docling_config(url.join("/").unwrap(), DoclingOcrEngine::EasyOcr),
        &resilience(0),
    )
    .unwrap();
    assert_eq!(parser.kind(), "docling_serve");
    let chunks = tokio::time::timeout(
        Duration::from_secs(10),
        parser.parse("保固手冊.pdf", b"%PDF-1.7 fake"),
    )
    .await
    .expect("no hang")
    .expect("parse");

    let requests = recorded.lock().unwrap().clone();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.path, "/v1/convert/file");
    assert!(request.headers["content-type"].starts_with("multipart/form-data"));
    assert_eq!(request.headers["x-api-key"], "docling-secret");
    assert_eq!(form_field(&request.body, "to_formats"), vec!["json"]);
    assert_eq!(form_field(&request.body, "do_ocr"), vec!["true"]);
    assert_eq!(form_field(&request.body, "ocr_engine"), vec!["easyocr"]);
    assert_eq!(
        form_field(&request.body, "ocr_lang"),
        vec!["chi_tra", "eng"]
    );
    assert_eq!(
        form_field(&request.body, "do_table_structure"),
        vec!["true"]
    );
    assert_eq!(form_field(&request.body, "table_mode"), vec!["accurate"]);
    assert!(!request.body.contains("rapidocr"));
    assert!(request.body.contains("name=\"files\""));
    assert!(request.body.contains("%PDF-1.7 fake"));

    assert_eq!(chunks.len(), 3, "{chunks:#?}");
    let section14 = vec!["產品保固手冊".to_owned(), "第14條 保固範圍".to_owned()];
    assert_eq!(chunks[0].headings, section14);
    assert_eq!(chunks[0].page_no, Some(1));
    assert_eq!(
        chunks[0].text,
        "本產品自購買日起保固一年。\n\n| 料號 | 保固期 |\n| --- | --- |\n| RMA-2026 | 12 \\| 個月 |"
    );
    assert_eq!(
        chunks[0].bboxes,
        vec![
            BBox {
                page_no: 1,
                l: 72.5,
                t: 730.25,
                r: 420.75,
                b: 712.5,
                coord_origin: "BOTTOMLEFT".to_owned()
            },
            BBox {
                page_no: 1,
                l: 72.0,
                t: 700.0,
                r: 500.0,
                b: 600.0,
                coord_origin: "BOTTOMLEFT".to_owned()
            },
        ]
    );
    assert_eq!(chunks[1].headings, section14);
    assert_eq!(chunks[1].page_no, Some(2));
    assert_eq!(chunks[1].text, "- RMA-2026 需附發票。");
    assert_eq!(chunks[1].bboxes[0].page_no, 2);
    assert_eq!(
        chunks[2].headings,
        vec!["產品保固手冊".to_owned(), "第15條 例外".to_owned()]
    );
    assert_eq!(chunks[2].text, "人為損壞不在保固範圍。");
    assert!(
        chunks.iter().all(|c| !c.text.contains("第 1 頁")),
        "furniture must be dropped"
    );
}

#[tokio::test]
async fn docling_keeps_page_headers_with_content_and_drops_page_numbers() {
    let text = |index: usize, label: &str, layer: &str, page: u32, top: f32, value: &str| {
        serde_json::json!({
            "self_ref": format!("#/texts/{index}"),
            "parent": {"$ref": if layer == "furniture" { "#/furniture" } else { "#/body" }},
            "children": [], "content_layer": layer, "label": label,
            "prov": prov(page, 72.0, top, 500.0, top - 15.0), "orig": value, "text": value
        })
    };
    let furniture: Vec<_> = [0, 1, 2, 4, 5, 6, 8, 9]
        .iter()
        .map(|i| serde_json::json!({"$ref": format!("#/texts/{i}")}))
        .collect();
    let document = serde_json::json!({
        "schema_name": "DoclingDocument", "version": "1.5.0", "name": "fax",
        "furniture": {"self_ref": "#/furniture", "children": furniture, "content_layer": "furniture", "name": "_root_", "label": "unspecified"},
        "body": {"self_ref": "#/body", "children": [{"$ref": "#/texts/3"}, {"$ref": "#/texts/7"}], "content_layer": "body", "name": "_root_", "label": "unspecified"},
        "groups": [], "pictures": [], "tables": [],
        "texts": [
            text(0, "page_header", "furniture", 1, 820.0, "To:23163538"),
            text(1, "page_header", "furniture", 1, 805.0, "18/06/2013 10:21 #145 P.001/002"),
            text(2, "page_footer", "furniture", 1, 30.0, "第 1 頁"),
            text(3, "text", "body", 1, 700.0, "地政士業務檢查紀錄表"),
            text(4, "page_footer", "furniture", 1, 45.0, "機密文件 請勿外流"),
            text(5, "page_header", "furniture", 2, 820.0, "To:23163538"),
            text(6, "page_footer", "furniture", 2, 30.0, "Page 2 of 2"),
            text(7, "text", "body", 2, 700.0, "檢查結果：合格"),
            text(8, "page_footer", "furniture", 2, 45.0, "機密文件 請勿外流"),
            text(9, "page_header", "furniture", 2, 805.0, "18/06/2013 10:22 #145 P.002/002")
        ]
    });
    let payload = serde_json::json!({
        "document": {"filename": "fax.pdf", "md_content": null, "json_content": document,
                     "html_content": null, "text_content": null, "doctags_content": null},
        "status": "success", "errors": [], "processing_time": 0.5, "timings": {}
    })
    .to_string();
    let (url, _) = mock_server(Arc::new(move |_| (200, payload.clone()))).await;
    let parser = DoclingServeParser::new(
        &docling_config(url.join("/").unwrap(), DoclingOcrEngine::EasyOcr),
        &resilience(0),
    )
    .unwrap();
    let chunks = tokio::time::timeout(
        Duration::from_secs(10),
        parser.parse("fax.pdf", b"%PDF-1.7 fake"),
    )
    .await
    .expect("no hang")
    .expect("parse");

    assert_eq!(chunks.len(), 2, "{chunks:#?}");
    assert_eq!(chunks[0].page_no, Some(1));
    assert_eq!(
        chunks[0].text,
        "To:23163538\n\n18/06/2013 10:21 #145 P.001/002\n\n地政士業務檢查紀錄表\n\n機密文件 請勿外流",
        "page 1 headers come before its body and its footer after; the page number is dropped"
    );
    assert_eq!(chunks[0].bboxes.len(), 4);
    assert_eq!(chunks[0].bboxes[0].t, 820.0);
    assert_eq!(chunks[1].page_no, Some(2));
    assert_eq!(
        chunks[1].text, "18/06/2013 10:22 #145 P.002/002\n\n檢查結果：合格",
        "text repeated from page 1 and the page number are not indexed again"
    );
}

#[tokio::test]
async fn docling_retries_transient_failures_and_reports_conversion_errors() {
    let payload = docling_response();
    let (url, recorded) = mock_server(Arc::new(move |index| {
        if index == 0 {
            (503, "{\"detail\":\"busy\"}".to_owned())
        } else {
            (200, payload.clone())
        }
    }))
    .await;
    let parser = DoclingServeParser::new(
        &docling_config(url, DoclingOcrEngine::Tesseract),
        &resilience(2),
    )
    .unwrap();
    let chunks = parser.parse("a.pdf", b"pdf").await.expect("retry succeeds");
    assert_eq!(chunks.len(), 3);
    let requests = recorded.lock().unwrap().clone();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert_eq!(form_field(&request.body, "ocr_engine"), vec!["tesseract"]);
    }

    let failure = serde_json::json!({
        "document": {"filename": "a.pdf", "json_content": null},
        "status": "failure", "errors": [{"component_type": "pipeline", "module_name": "x", "error_message": "corrupt"}]
    })
    .to_string();
    let (url, _) = mock_server(Arc::new(move |_| (200, failure.clone()))).await;
    let parser = DoclingServeParser::new(
        &docling_config(url, DoclingOcrEngine::OcrMac),
        &resilience(0),
    )
    .unwrap();
    match parser.parse("a.pdf", b"pdf").await {
        Err(AppError::UpstreamInvalidResponse { provider, message }) => {
            assert_eq!(provider, "docling_serve");
            assert!(message.contains("corrupt"), "{message}");
        }
        other => panic!("expected invalid response, got {other:?}"),
    }
}

#[tokio::test]
async fn docling_multi_ocr_engines_and_vlm_pipelines_enforce_origin_policy() {
    use yuuzu_rag::config::{AppConfig, DoclingVlmApiConfig, ensure_allowed_origin};

    // Every compliant GPU/CPU/VLM OCR engine parses cleanly
    for (name, expected) in [
        ("tesseract", DoclingOcrEngine::Tesseract),
        ("tesseract_best", DoclingOcrEngine::TesseractBest),
        ("tesserocr", DoclingOcrEngine::TesserOcr),
        ("easyocr", DoclingOcrEngine::EasyOcr),
        ("nemotron_parse", DoclingOcrEngine::NemotronParse),
        ("ndlocr_lite", DoclingOcrEngine::NdlOcrLite),
        ("granite_docling", DoclingOcrEngine::GraniteDocling),
        ("granite_vision", DoclingOcrEngine::GraniteVision),
        ("smoldocling", DoclingOcrEngine::SmolDocling),
        ("vlm_api", DoclingOcrEngine::VlmApi),
        ("hybrid", DoclingOcrEngine::Hybrid),
        ("ocrmac", DoclingOcrEngine::OcrMac),
    ] {
        let parsed: DoclingOcrEngine = name.parse().expect(name);
        assert_eq!(parsed, expected);
        assert_eq!(parsed.as_str(), name);
    }

    // Chinese-origin and Qwen-backed OCR / VLM models must be rejected
    for banned in [
        "rapidocr",
        "paddleocr",
        "got_ocr_2",
        "deepseekocr_ollama",
        "Qwen/Qwen2.5-VL-7B",
        "glm-ocr",
        "OpenGVLab/InternVL3",
        "monkeyocr",
        "hunyuan-ocr",
        "lightonai/LightOnOCR-2-1B",
        "datalab-to/chandra-ocr-2",
        "allenai/olmOCR-2",
        "datalab-to/surya-ocr-2.5",
    ] {
        assert!(
            ensure_allowed_origin("DOCLING_VLM_API_MODEL", banned).is_err(),
            "{banned} must be rejected by origin policy"
        );
    }

    // Nemotron-3.5-Parse routes via standard multipart form with ocr_engine=nemotron_parse
    let payload = docling_response();
    let (url, recorded) = mock_server(Arc::new(move |_| (200, payload.clone()))).await;
    let parser = DoclingServeParser::new(
        &docling_config(url.clone(), DoclingOcrEngine::NemotronParse),
        &resilience(0),
    )
    .unwrap();
    let chunks = parser.parse("scan.pdf", b"pdf").await.unwrap();
    assert_eq!(chunks.len(), 3);
    let req0 = recorded.lock().unwrap()[0].clone();
    assert_eq!(form_field(&req0.body, "pipeline"), vec!["standard"]);
    assert_eq!(form_field(&req0.body, "ocr_engine"), vec!["nemotron_parse"]);

    // Granite-Docling routes via pipeline=vlm + vlm_pipeline_model=granite_docling
    let parser = DoclingServeParser::new(
        &docling_config(url.clone(), DoclingOcrEngine::GraniteDocling),
        &resilience(0),
    )
    .unwrap();
    parser.parse("scan.pdf", b"pdf").await.unwrap();
    let req1 = recorded.lock().unwrap()[1].clone();
    assert_eq!(form_field(&req1.body, "pipeline"), vec!["vlm"]);
    assert_eq!(
        form_field(&req1.body, "vlm_pipeline_model"),
        vec!["granite_docling"]
    );

    // VLM API routes directly via standard pipeline + ocr_engine=vlm_api + vlm_pipeline_model_api JSON
    let mut vlm_cfg = docling_config(url, DoclingOcrEngine::VlmApi);
    vlm_cfg.images_scale = Some(2.5);
    vlm_cfg.vlm_api = Some(DoclingVlmApiConfig {
        url: Url::parse("https://api.openai.com/v1").unwrap(),
        api_key: Some("sk-test-vlm".to_owned().into()),
        model: yuuzu_rag::domain::NonEmptyString::new("gpt-4.1").unwrap(),
        prompt: Some("Preserve Traditional Chinese".to_owned()),
        custom_provider: false,
        extra_headers: Default::default(),
    });
    let parser = DoclingServeParser::new(&vlm_cfg, &resilience(0)).unwrap();
    parser.parse("handwritten.pdf", b"pdf").await.unwrap();
    let req2 = recorded.lock().unwrap()[2].clone();
    assert_eq!(form_field(&req2.body, "pipeline"), vec!["standard"]);
    assert_eq!(form_field(&req2.body, "ocr_engine"), vec!["vlm_api"]);
    assert_eq!(form_field(&req2.body, "ocr_preset"), vec!["vlm_api"]);
    assert_eq!(form_field(&req2.body, "vlm_custom_provider"), vec!["false"]);
    assert_eq!(form_field(&req2.body, "images_scale"), vec!["2.5"]);
    let raw_api = form_field(&req2.body, "vlm_pipeline_model_api");
    assert_eq!(raw_api.len(), 1);
    let parsed_api: serde_json::Value = serde_json::from_str(&raw_api[0]).unwrap();
    assert_eq!(
        parsed_api["url"],
        "https://api.openai.com/v1/chat/completions"
    );
    assert_eq!(parsed_api["headers"]["Authorization"], "Bearer sk-test-vlm");
    assert_eq!(parsed_api["params"]["model"], "gpt-4.1");
    assert_eq!(parsed_api["prompt"], "Preserve Traditional Chinese");
    assert_eq!(parsed_api["response_format"], "markdown");
    assert_eq!(parsed_api["concurrency"], 4);

    // Hybrid stays on the standard pipeline and carries the same VLM options for hard pages
    let mut hybrid_cfg = vlm_cfg.clone();
    hybrid_cfg.ocr_engine = DoclingOcrEngine::Hybrid;
    let parser = DoclingServeParser::new(&hybrid_cfg, &resilience(0)).unwrap();
    parser.parse("mixed.pdf", b"pdf").await.unwrap();
    let req3 = recorded.lock().unwrap()[3].clone();
    assert_eq!(form_field(&req3.body, "pipeline"), vec!["standard"]);
    assert_eq!(form_field(&req3.body, "ocr_engine"), vec!["hybrid"]);
    assert_eq!(form_field(&req3.body, "vlm_custom_provider"), vec!["false"]);
    let hybrid_api: serde_json::Value =
        serde_json::from_str(&form_field(&req3.body, "vlm_pipeline_model_api")[0]).unwrap();
    assert_eq!(hybrid_api["params"]["model"], "gpt-4.1");
    assert_eq!(hybrid_api["headers"]["Authorization"], "Bearer sk-test-vlm");

    // VLM custom_provider skips model-origin exclusion and forwards extra_headers + vlm_custom_provider=true
    let mut custom_vlm_cfg = vlm_cfg.clone();
    let mut custom_headers = reqwest::header::HeaderMap::new();
    custom_headers.insert(
        reqwest::header::HeaderName::from_static("x-gateway-tenant"),
        reqwest::header::HeaderValue::from_static("tenant-a"),
    );
    custom_headers.insert(
        reqwest::header::AUTHORIZATION,
        reqwest::header::HeaderValue::from_static("ApiKey override-secret"),
    );
    custom_vlm_cfg.vlm_api = Some(DoclingVlmApiConfig {
        url: Url::parse("http://127.0.0.1:11434/v1").unwrap(),
        api_key: Some("sk-ignored".to_owned().into()),
        model: yuuzu_rag::domain::NonEmptyString::new("qwen2.5-vl-72b").unwrap(),
        prompt: None,
        custom_provider: true,
        extra_headers: custom_headers,
    });
    let parser = DoclingServeParser::new(&custom_vlm_cfg, &resilience(0)).unwrap();
    parser.parse("handwritten.pdf", b"pdf").await.unwrap();
    let req4 = recorded.lock().unwrap()[4].clone();
    assert_eq!(form_field(&req4.body, "pipeline"), vec!["standard"]);
    assert_eq!(form_field(&req4.body, "ocr_engine"), vec!["vlm_api"]);
    assert_eq!(form_field(&req4.body, "vlm_custom_provider"), vec!["true"]);
    let custom_api: serde_json::Value =
        serde_json::from_str(&form_field(&req4.body, "vlm_pipeline_model_api")[0]).unwrap();
    assert_eq!(custom_api["params"]["model"], "qwen2.5-vl-72b");
    assert_eq!(custom_api["headers"]["x-gateway-tenant"], "tenant-a");
    assert_eq!(
        custom_api["headers"]["authorization"],
        "ApiKey override-secret"
    );
    assert!(custom_api["headers"].get("Authorization").is_none());

    // Non-custom VLM still rejects excluded model names
    let mut non_custom_banned = custom_vlm_cfg.clone();
    non_custom_banned.vlm_api.as_mut().unwrap().custom_provider = false;
    assert!(DoclingServeParser::new(&non_custom_banned, &resilience(0)).is_err());

    hybrid_cfg.vlm_api = None;
    assert!(DoclingServeParser::new(&hybrid_cfg, &resilience(0)).is_err());

    // Env config requires DOCLING_VLM_API_URL + MODEL when DOCLING_OCR_ENGINE=vlm_api
    let mut env = HashMap::from([
        ("PARSER_PROVIDER".to_owned(), "docling_serve".to_owned()),
        (
            "DOCLING_SERVE_URL".to_owned(),
            "http://127.0.0.1:5001".to_owned(),
        ),
        ("DOCLING_OCR_ENGINE".to_owned(), "vlm_api".to_owned()),
        (
            "LLM_BASE_URL".to_owned(),
            "http://127.0.0.1:18099/v1".to_owned(),
        ),
        ("LLM_API_KEY".to_owned(), "k".to_owned()),
        ("LLM_MODEL".to_owned(), "gpt-4.1-mini".to_owned()),
        (
            "EMBEDDING_BASE_URL".to_owned(),
            "http://127.0.0.1:18099/v1".to_owned(),
        ),
        ("EMBEDDING_API_KEY".to_owned(), "k".to_owned()),
        (
            "EMBEDDING_MODEL".to_owned(),
            "text-embedding-3-small".to_owned(),
        ),
        ("EMBEDDING_DIM".to_owned(), "1536".to_owned()),
        ("QDRANT_URL".to_owned(), "http://127.0.0.1:6334".to_owned()),
    ]);
    assert!(AppConfig::from_map(&env).is_err());
    env.insert(
        "DOCLING_VLM_API_URL".to_owned(),
        "http://127.0.0.1:11434/v1".to_owned(),
    );
    env.insert("DOCLING_VLM_API_MODEL".to_owned(), "gemma3:12b".to_owned());
    let ok = AppConfig::from_map(&env).expect("valid vlm_api config");
    assert_eq!(ok.parser.kind(), "docling_serve");

    // hybrid needs the same VLM endpoint, supports optional DOCLING_HYBRID_MIN_CONF & DOCLING_PAGE_BATCH_SIZE
    env.insert("DOCLING_OCR_ENGINE".to_owned(), "hybrid".to_owned());
    env.insert("DOCLING_HYBRID_MIN_CONF".to_owned(), "0.95".to_owned());
    env.insert("DOCLING_PAGE_BATCH_SIZE".to_owned(), "6".to_owned());
    let hybrid_env_cfg = AppConfig::from_map(&env).expect("valid hybrid config with threshold");
    let yuuzu_rag::config::ParserConfig::DoclingServe(docling_env_cfg) = &hybrid_env_cfg.parser
    else {
        panic!("expected docling_serve");
    };
    assert_eq!(docling_env_cfg.hybrid_min_conf, Some(0.95));
    assert_eq!(docling_env_cfg.page_batch_size, 6);

    for bad_conf in ["-0.1", "1.05", "NaN"] {
        env.insert("DOCLING_HYBRID_MIN_CONF".to_owned(), bad_conf.to_owned());
        assert!(
            AppConfig::from_map(&env).is_err(),
            "bad hybrid_min_conf={bad_conf} must fail"
        );
    }
    env.remove("DOCLING_HYBRID_MIN_CONF");
    env.remove("DOCLING_VLM_API_URL");
    assert!(AppConfig::from_map(&env).is_err());
}

fn minimal_blank_pdf(page_count: usize) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let mut push_obj = |body: &str| {
        offsets.push(out.len());
        let id = offsets.len() - 1;
        out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    push_obj("<< /Type /Catalog /Pages 2 0 R >>");
    let kids: Vec<String> = (0..page_count).map(|i| format!("{} 0 R", i + 3)).collect();
    push_obj(&format!(
        "<< /Type /Pages /Kids [{}] /Count {} >>",
        kids.join(" "),
        page_count
    ));
    for _ in 0..page_count {
        push_obj("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] >>");
    }
    let xref_offset = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes());
    for off in offsets.iter().skip(1) {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    out
}

#[tokio::test]
async fn docling_batches_long_pdfs_with_page_range_and_sends_hybrid_min_conf() {
    let batch1 = serde_json::json!({
        "document": {
            "filename": "long.pdf",
            "json_content": {
                "schema_name": "DoclingDocument",
                "version": "1.5.0",
                "name": "long",
                "body": {"self_ref": "#/body", "children": [{"$ref": "#/texts/1"}, {"$ref": "#/texts/2"}]},
                "furniture": {"self_ref": "#/furniture", "children": [{"$ref": "#/texts/0"}]},
                "texts": [
                    {"self_ref": "#/texts/0", "content_layer": "furniture", "label": "page_header",
                     "prov": prov(1, 40.0, 20.0, 300.0, 40.0), "text": "公司內部傳真表頭"},
                    {"self_ref": "#/texts/1", "content_layer": "body", "label": "text",
                     "prov": prov(1, 40.0, 80.0, 500.0, 120.0), "text": "第一頁正文內容"},
                    {"self_ref": "#/texts/2", "content_layer": "body", "label": "text",
                     "prov": prov(2, 40.0, 80.0, 500.0, 120.0), "text": "第二頁正文內容"}
                ],
                "tables": [], "groups": [], "pictures": [], "pages": {}
            }
        },
        "status": "success",
        "errors": []
    })
    .to_string();
    let batch2 = serde_json::json!({
        "document": {
            "filename": "long.pdf",
            "json_content": {
                "schema_name": "DoclingDocument",
                "version": "1.5.0",
                "name": "long",
                "body": {"self_ref": "#/body", "children": [{"$ref": "#/texts/1"}]},
                "furniture": {"self_ref": "#/furniture", "children": [{"$ref": "#/texts/0"}]},
                "texts": [
                    {"self_ref": "#/texts/0", "content_layer": "furniture", "label": "page_header",
                     "prov": prov(3, 40.0, 20.0, 300.0, 40.0), "text": "公司內部傳真表頭"},
                    {"self_ref": "#/texts/1", "content_layer": "body", "label": "text",
                     "prov": prov(3, 40.0, 80.0, 500.0, 120.0), "text": "第三頁正文內容"}
                ],
                "tables": [], "groups": [], "pictures": [], "pages": {}
            }
        },
        "status": "success",
        "errors": []
    })
    .to_string();

    let (url, recorded) = mock_server(Arc::new(move |idx| {
        if idx == 0 {
            (200, batch1.clone())
        } else {
            (200, batch2.clone())
        }
    }))
    .await;

    let mut cfg = docling_config(url, DoclingOcrEngine::Hybrid);
    cfg.hybrid_min_conf = Some(0.95);
    cfg.page_batch_size = 2;
    cfg.vlm_api = Some(yuuzu_rag::config::DoclingVlmApiConfig {
        url: Url::parse("https://api.openai.com/v1").unwrap(),
        api_key: Some("sk-test".to_owned().into()),
        model: yuuzu_rag::domain::NonEmptyString::new("gpt-4.1").unwrap(),
        prompt: None,
        custom_provider: false,
        extra_headers: Default::default(),
    });
    let parser = DoclingServeParser::new(&cfg, &resilience(0)).unwrap();
    let pdf = minimal_blank_pdf(3);
    let chunks = parser.parse("long.pdf", &pdf).await.unwrap();

    let reqs = recorded.lock().unwrap();
    assert_eq!(
        reqs.len(),
        2,
        "3-page PDF with batch_size=2 sends 2 batches"
    );
    assert_eq!(form_field(&reqs[0].body, "page_range"), vec!["1", "2"]);
    assert_eq!(form_field(&reqs[1].body, "page_range"), vec!["3", "3"]);
    assert_eq!(form_field(&reqs[0].body, "hybrid_min_conf"), vec!["0.95"]);
    assert_eq!(form_field(&reqs[1].body, "hybrid_min_conf"), vec!["0.95"]);
    assert_eq!(form_field(&reqs[0].body, "force_ocr"), vec!["true"]);

    let combined: String = chunks
        .iter()
        .map(|c| c.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(combined.contains("第一頁正文內容"));
    assert!(combined.contains("第二頁正文內容"));
    assert!(combined.contains("第三頁正文內容"));
    assert_eq!(
        combined.matches("公司內部傳真表頭").count(),
        1,
        "running header must be deduplicated across page_range batches: {combined}"
    );
}

// ---------------------------------------------------------------- filters

fn retrieved(score: f32, index: u32) -> RetrievedChunk {
    RetrievedChunk {
        score,
        content: format!("chunk {index}"),
        metadata: ChunkMetadata {
            chunk_id: Uuid::from_u128(u128::from(index) + 100),
            kb_id: format!("kb{index}"),
            doc_id: format!("doc{index}"),
            filename: format!("檔案{index}.pdf"),
            source_hash: "hash".to_owned(),
            acl_groups: vec!["hr".to_owned()],
            template_type: "general".to_owned(),
            effective_date: None,
            chunk_index: index,
            page_no: Some(index + 1),
            headings: vec![],
            bboxes: vec![bbox(index + 1, 5.0)],
            enabled: true,
        },
    }
}

#[test]
fn threshold_filter_keeps_equal_and_drops_lower_and_nan() {
    let chunks = vec![
        retrieved(0.9, 0),
        retrieved(0.35, 1),
        retrieved(0.3499, 2),
        retrieved(f32::NAN, 3),
        retrieved(0.5, 4),
    ];
    let kept: Vec<u32> = filter_by_threshold(chunks, 0.35)
        .iter()
        .map(|c| c.metadata.chunk_index)
        .collect();
    assert_eq!(kept, vec![0, 1, 4]);
    assert!(filter_by_threshold(vec![retrieved(0.0, 0)], 0.0).len() == 1);
}

#[test]
fn citations_follow_appearance_order_dedup_and_ignore_invalid_markers() {
    let chunks = vec![retrieved(0.9, 0), retrieved(0.8, 1), retrieved(0.7, 2)];
    let answer = "依據[2]與[1]可知，另見[1]、[0]、[99]、[a]、[ 3 ]、[3.5]。";
    let citations = extract_citations(answer, &chunks);
    let indices: Vec<u32> = citations.iter().map(|c| c.index).collect();
    assert_eq!(indices, vec![2, 1]);
    let first = &citations[0];
    let source = &chunks[1];
    assert_eq!(first.chunk_id, source.metadata.chunk_id);
    assert_eq!(first.kb_id, "kb1");
    assert_eq!(first.doc_id, "doc1");
    assert_eq!(first.filename, "檔案1.pdf");
    assert_eq!(first.page_no, Some(2));
    assert_eq!(first.bboxes, source.metadata.bboxes);
    assert_eq!(first.score, 0.8);
    assert!(extract_citations("沒有引用", &chunks).is_empty());
    assert!(extract_citations("[1]", &[]).is_empty());
}
