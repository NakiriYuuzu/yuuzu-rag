"""Unified compliant multi-OCR ASGI gateway wrapping official docling-serve.

Preserves the exact `/v1/convert/file` multipart contract and `DoclingDocument`
JSON response expected by `yuuzu-rag`, while adding high-accuracy non-Chinese
OCR engines alongside Docling's standard and VLM pipelines:

- `nemotron_parse`: NVIDIA Nemotron-3.5-Parse (0.631B C-RADIOv4 + mBART,
  OpenMDW-1.1). Runs in BF16 on CUDA (~1.6 GB VRAM, 2-4s/page) or FP32 on CPU.
  Emits native reading order, headings, LaTeX->Docling tables, and pixel bboxes.
  Pages run in batches of `NEMOTRON_BATCH_SIZE`; image-only pages scanned below
  90 DPI are read from the native raster; pages left nearly empty because they are
  vertical writing are re-read with NDLOCR-Lite when it is installed.
- `tesseract_best`: Docling StandardPdfPipeline + TableFormer with Tesseract
  13 MB float LSTM `tessdata_best` weights (`chi_tra`, `chi_tra_vert`, `eng`).
- `ndlocr_lite`: National Diet Library (Japan) NDLOCR-Lite v2 pure-CPU ONNX
  (DEIMv2 + PARSeq, CC-BY-4.0) when installed in the image; Japanese shinjitai
  in its output are folded to Traditional Chinese.
- `hybrid`: every page is read locally first (Nemotron on CUDA, NDLOCR-Lite on CPU);
  pages the local engine is unsure of are re-read by the OpenAI-compatible vision
  model described in `vlm_pipeline_model_api`. A page whose remote call fails keeps
  its local text. Needs `DOCLING_SERVE_ENABLE_REMOTE_SERVICES=true`.
- `vlm_api`: every page is rendered and sent directly to the OpenAI-compatible
  vision model in `vlm_pipeline_model_api` via `_vlm_transcribe` (retries with
  `max_tokens` when an endpoint rejects `max_completion_tokens`, and fails
  explicitly on remote errors instead of emitting blank pages). Needs
  `DOCLING_SERVE_ENABLE_REMOTE_SERVICES=true`.
- All other compliant engines (`tesseract`, `tesserocr`, `easyocr`,
  `granite_docling`, `granite_vision`, `smoldocling`) are forwarded
  verbatim to the in-process `docling-serve` ASGI application.
"""

from __future__ import annotations

import asyncio
import gc
import hmac
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path
from typing import Any

from starlette.responses import JSONResponse

_log = logging.getLogger("yuuzu.ocr_gateway")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))

TESSDATA_BEST_DIR = Path(os.environ.get("TESSDATA_BEST_DIR", "/usr/share/tesseract/tessdata_best"))
NEMOTRON_MODEL_ID = os.environ.get("NEMOTRON_PARSE_MODEL", "nvidia/Nemotron-3.5-Parse")
NEMOTRON_MAX_NEW_TOKENS = int(os.environ.get("NEMOTRON_MAX_NEW_TOKENS", "3072"))
NEMOTRON_BATCH_SIZE = max(1, int(os.environ.get("NEMOTRON_BATCH_SIZE", "4")))
NEMOTRON_SPARSE_CHARS = 400
LOW_DPI_THRESHOLD = 90.0
# Hybrid escalation thresholds, measured on 20 real and degraded pages: Nemotron's mean
# greedy-token probability over text was >= 0.987 on pages it read well and <= 0.971 on
# pages it misread; NDLOCR-Lite's character-weighted line confidence was >= 0.937 and <= 0.898.
HYBRID_NEMOTRON_MIN_CONF = max(0.0, min(1.0, float(os.environ.get("HYBRID_NEMOTRON_MIN_CONF", "0.98"))))
HYBRID_NDLOCR_MIN_CONF = max(0.0, min(1.0, float(os.environ.get("HYBRID_NDLOCR_MIN_CONF", "0.92"))))
VLM_MAX_SIDE = 2000
# Keeps one stalled remote page well inside the client's whole-document timeout.
VLM_PAGE_TIMEOUT_CAP_SECS = max(10.0, float(os.environ.get("DOCLING_VLM_PAGE_TIMEOUT_SECS", "120")))

# NDLOCR-Lite is trained on Japanese print and answers Traditional Chinese pages with
# shinjitai and katakana look-alikes; only forms Traditional Chinese never uses are folded.
_JP_TO_TC = str.maketrans(
    "国図区単処収総検権証発経済関帯鉄当応対価売読続戦満栄来実写礼広拠挙歩毎気竜楽薬鉱駅囲営円塩仮会絵拡覚学勧巻陥帰旧峡狭暁駆径茎恵渓継軽鶏県険圏剣顕験厳恒号黒砕斎剤雑参惨桟蚕賛残歯児辞湿釈寿従渋獣縦粛叙将焼称渉奨条状乗浄剰畳縄壌嬢譲醸触嘱寝尽粋酔随髄枢数瀬声静斉摂窃専浅潜銭践繊禅双壮争荘捜挿巣曽装騒増蔵臓属堕体滞滝択沢担胆団弾断遅昼鋳庁徴聴勅逓転伝灯党盗稲闘徳独届弐悩脳覇拝廃麦髪抜晩蛮浜払仏変辺舗宝豊没麺黙訳与誉揺様謡頼乱覧両猟緑涙塁励隷霊齢暦歴恋炉労楼録湾姫渇歓観穏隠犠掲蛍戯虚挟薫倹説税脱鋭悦閲隣戻郷縁姉黄横呉娯遥欧殴桜画壊懐殻寛亀撃献ニーロエカタトハ",
    "國圖區單處收總檢權證發經濟關帶鐵當應對價賣讀續戰滿榮來實寫禮廣據舉步每氣龍樂藥礦驛圍營圓鹽假會繪擴覺學勸卷陷歸舊峽狹曉驅徑莖惠溪繼輕雞縣險圈劍顯驗嚴恆號黑碎齋劑雜參慘棧蠶贊殘齒兒辭濕釋壽從澀獸縱肅敘將燒稱涉獎條狀乘淨剩疊繩壤孃讓釀觸囑寢盡粹醉隨髓樞數瀨聲靜齊攝竊專淺潛錢踐纖禪雙壯爭莊搜插巢曾裝騷增藏臟屬墮體滯瀧擇澤擔膽團彈斷遲晝鑄廳徵聽敕遞轉傳燈黨盜稻鬥德獨屆貳惱腦霸拜廢麥髮拔晚蠻濱拂佛變邊舖寶豐沒麵默譯與譽搖樣謠賴亂覽兩獵綠淚壘勵隸靈齡曆歷戀爐勞樓錄灣姬渴歡觀穩隱犧揭螢戲虛挾薰儉說稅脫銳悅閱鄰戾鄉緣姊黃橫吳娛遙歐毆櫻畫壞懷殼寬龜擊獻二一口工力夕卜八",
)

BANNED_MARKERS = (
    "rapidocr",
    "paddle",
    "got_ocr",
    "got-ocr",
    "deepseek",
    "qwen",
    "glm-ocr",
    "glm_ocr",
    "internvl",
    "monkeyocr",
    "hunyuan",
    "mineru",
    "lightonocr",
    "chandra",
    "olmocr",
    "surya-ocr-2",
)

CUSTOM_ENGINES = {"nemotron_parse", "tesseract_best", "ndlocr_lite", "hybrid", "vlm_api"}

_nemotron_lock = threading.Lock()
_nemotron_bundle: tuple[Any, Any, Any, str, Any] | None = None
_tess_best_lock = threading.Lock()
_tess_best_converters: dict[tuple[Any, ...], Any] = {}


def _is_vlm_custom_provider(fields: dict[str, list[str]]) -> bool:
    vals = fields.get("vlm_custom_provider", ())
    return len(vals) == 1 and (vals[0] or "").strip().lower() in ("true", "1", "yes")


def _check_compliance(fields: dict[str, list[str]]) -> str | None:
    keys = (
        "ocr_engine",
        "ocr_preset",
        "vlm_pipeline_model",
        "vlm_pipeline_model_local",
    )
    for key in keys:
        for val in fields.get(key, ()):
            low = val.lower()
            for marker in BANNED_MARKERS:
                if marker in low:
                    return (
                        f"{key} is excluded by the model-origin policy (matched `{marker}`)"
                    )
    if not _is_vlm_custom_provider(fields):
        for raw in fields.get("vlm_pipeline_model_api", ()):
            target = raw
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    params = parsed.get("params")
                    if isinstance(params, dict) and isinstance(params.get("model"), str):
                        target = params["model"]
            except Exception:
                pass
            low = target.lower()
            for marker in BANNED_MARKERS:
                if marker in low:
                    return (
                        f"vlm_pipeline_model_api is excluded by the model-origin policy (matched `{marker}`)"
                    )
    return None


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, list[str]], list[tuple[str, bytes]]]:
    fields: dict[str, list[str]] = {}
    files: list[tuple[str, bytes]] = []
    if not content_type or "multipart/form-data" not in content_type.lower():
        return fields, files
    raw_msg = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        + body
    )
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files.append((filename, payload))
        else:
            fields.setdefault(name, []).append(payload.decode("utf-8", errors="replace"))
    return fields, files


def _parse_page_range(fields: dict[str, list[str]]) -> tuple[int, int] | None:
    vals = [v.strip() for v in fields.get("page_range", ()) if v and v.strip()]
    if not vals:
        return None
    parts: list[str] = []
    for val in vals:
        cleaned = val.strip("[]() ")
        if "," in cleaned:
            parts.extend(p.strip() for p in cleaned.split(",") if p.strip())
        elif "-" in cleaned and not cleaned.startswith("-"):
            parts.extend(p.strip() for p in cleaned.split("-", 1) if p.strip())
        else:
            parts.append(cleaned)
    if len(parts) != 2:
        raise ValueError(f"page_range must provide 2 positive integers [start, end], got {vals!r}")
    start, end = int(parts[0]), int(parts[1])
    if start < 1 or end < start:
        raise ValueError(f"page_range requires 1 <= start <= end, got ({start}, {end})")
    return (start, end)


def _parse_hybrid_min_conf(fields: dict[str, list[str]]) -> float | None:
    vals = [v.strip() for v in fields.get("hybrid_min_conf", ()) if v and v.strip()]
    if not vals:
        return None
    val = float(vals[-1])
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"hybrid_min_conf must be within 0.0..=1.0, got {val}")
    return val


def _page_indices(total: int, page_range: tuple[int, int] | None) -> range:
    if total <= 0:
        return range(0)
    if page_range is None:
        return range(total)
    start, end = page_range
    lo = max(0, start - 1)
    hi = min(total, end)
    return range(lo, hi) if lo < hi else range(0)


def _render_file_pages(
    filename: str,
    data: bytes,
    images_scale: float,
    page_range: tuple[int, int] | None = None,
) -> list[tuple[int, Any, float, float]]:
    """Return list of `(page_no_1based, PIL.Image RGB, page_width_pt, page_height_pt)`."""
    from PIL import Image

    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        import pypdfium2 as pdfium

        dpi_scale = max(1.0, min(4.0, images_scale)) * (100.0 / 72.0)  # scale=2.0 -> 200 DPI
        pdf = pdfium.PdfDocument(data)
        pages: list[tuple[int, Any, float, float]] = []
        try:
            for idx in _page_indices(len(pdf), page_range):
                page = pdf[idx]
                w_pt, h_pt = page.get_size()
                bmp = page.render(scale=dpi_scale)
                img = bmp.to_pil().convert("RGB")
                pages.append((idx + 1, img, float(w_pt), float(h_pt)))
        finally:
            pdf.close()
        return pages
    if page_range is not None and not (page_range[0] <= 1 <= page_range[1]):
        return []
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return [(1, img, float(img.width), float(img.height))]


def _low_dpi_rasters(
    data: bytes, page_range: tuple[int, int] | None = None
) -> dict[int, tuple[Any, tuple[float, float, float, float]]]:
    """Native raster and its TOPLEFT region `(l, t, w, h)` in points for image-only PDF pages
    scanned below `LOW_DPI_THRESHOLD`, keyed by 1-based page number."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    found: dict[int, tuple[Any, tuple[float, float, float, float]]] = {}
    pdf = pdfium.PdfDocument(data)
    try:
        for idx in _page_indices(len(pdf), page_range):
            try:
                page = pdf[idx]
                objs = list(page.get_objects())
                if page.get_rotation() or len(objs) != 1 or objs[0].type != pdfium_c.FPDF_PAGEOBJ_IMAGE:
                    continue
                if page.get_textpage().count_chars():
                    continue
                image = objs[0]
                m = image.get_matrix()
                if m.a <= 0 or m.d <= 0 or abs(m.b) > 1e-6 or abs(m.c) > 1e-6:
                    continue
                meta = image.get_metadata()
                if not 0 < min(meta.horizontal_dpi, meta.vertical_dpi) < LOW_DPI_THRESHOLD:
                    continue
                raw = image.get_bitmap(render=False).to_pil().convert("RGB")
                left, bottom, right, top = image.get_bounds()
                _, h_pt = page.get_size()
                found[idx + 1] = (raw, (float(left), float(h_pt - top), float(right - left), float(top - bottom)))
            except Exception as exc:
                _log.warning("Page %d keeps the rendered image (native raster unavailable: %s)", idx + 1, exc)
    finally:
        pdf.close()
    return found


def _parse_latex_tabular(raw: str) -> list[list[str]]:
    """Parse LaTeX `\\begin{tabular}...\\end{tabular}` into rectangular row cells."""
    body = raw
    m = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", raw, re.S)
    if m:
        body = m.group(1)
    body = re.sub(r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^}]*\})", "", body)
    raw_rows = re.split(r"\\\\", body)
    rows: list[list[str]] = []
    for raw_row in raw_rows:
        line = raw_row.strip()
        if not line:
            continue
        cells: list[str] = []
        for raw_cell in line.split("&"):
            c = raw_cell.strip()
            # Unwrap \thead{...}, \textbf{...}, \textit{...}, \multicolumn{n}{align}{text}
            c = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{([^{}]*)\}", r"\1", c)
            for _ in range(3):
                c2 = re.sub(r"\\(?:thead|textbf|textit|emph|text)\{([^{}]*)\}", r"\1", c)
                if c2 == c:
                    break
                c = c2
            c = c.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&").strip()
            cells.append(c)
        if any(cells):
            rows.append(cells)
    if not rows:
        return []
    width = max(len(r) for r in rows)
    return [r + [""] * (width - len(r)) for r in rows]


def _parse_markdown_table(raw: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        inner = s.strip("|")
        cells = [c.strip() for c in inner.split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "---") for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return []
    width = max(len(r) for r in rows)
    return [r + [""] * (width - len(r)) for r in rows]


_NEMOTRON_BLOCK_RE = re.compile(
    r"<x_([0-9.]+)><y_([0-9.]+)>(.*?)<x_([0-9.]+)><y_([0-9.]+)><class_([^>]+)>",
    re.S,
)


_TAG_TOKEN_RE = re.compile(r"^<.*>$")
_MD_HEADING_RE = re.compile(r"(#{1,6})\s+(.+)")
_MD_LIST_RE = re.compile(r"(?:[-*+]|\d+[.)])\s+(.+)")


def _clean_heading_text(text: str) -> str:
    s = text.strip()
    s = re.sub(r"^#{1,6}\s*", "", s)
    if s.startswith("**") and s.endswith("**") and len(s) > 4:
        s = s[2:-2].strip()
    return s


def _strip_inline_bold(text: str) -> str:
    return re.sub(r"\*\*([^*]+)\*\*", r"\1", text)


def _new_docling_doc(filename: str) -> dict[str, Any]:
    return {
        "schema_name": "DoclingDocument",
        "version": "1.5.0",
        "name": Path(filename).stem,
        "origin": {"mimetype": "application/pdf", "binary_hash": 0, "filename": filename},
        "body": {
            "self_ref": "#/body",
            "children": [],
            "content_layer": "body",
            "name": "_root_",
            "label": "unspecified",
        },
        "furniture": {
            "self_ref": "#/furniture",
            "children": [],
            "content_layer": "furniture",
            "name": "_root_",
            "label": "unspecified",
        },
        "groups": [],
        "texts": [],
        "tables": [],
        "pictures": [],
        "pages": {},
    }


def _append_text(
    doc: dict[str, Any],
    *,
    label: str,
    text: str,
    page_no: int,
    bbox: dict[str, Any],
    level: int | None = None,
    content_layer: str = "body",
) -> None:
    cleaned = text.strip()
    if not cleaned:
        return
    idx = len(doc["texts"])
    ref = f"#/texts/{idx}"
    item: dict[str, Any] = {
        "self_ref": ref,
        "parent": {"$ref": "#/body" if content_layer == "body" else "#/furniture"},
        "children": [],
        "content_layer": content_layer,
        "label": label,
        "orig": cleaned,
        "text": cleaned,
        "prov": [{"page_no": page_no, "bbox": bbox, "charspan": [0, len(cleaned)]}],
    }
    if level is not None:
        item["level"] = level
    doc["texts"].append(item)
    target = doc["body"] if content_layer == "body" else doc["furniture"]
    target["children"].append({"$ref": ref})


def _append_table(
    doc: dict[str, Any],
    *,
    rows: list[list[str]],
    page_no: int,
    bbox: dict[str, Any],
) -> None:
    if not rows:
        return
    num_rows = len(rows)
    num_cols = max(len(r) for r in rows)
    cells = []
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            cells.append(
                {
                    "bbox": bbox,
                    "row_span": 1,
                    "col_span": 1,
                    "start_row_offset_idx": r_idx,
                    "end_row_offset_idx": r_idx + 1,
                    "start_col_offset_idx": c_idx,
                    "end_col_offset_idx": c_idx + 1,
                    "text": cell,
                    "column_header": r_idx == 0,
                    "row_header": False,
                    "row_section": False,
                }
            )
    idx = len(doc["tables"])
    ref = f"#/tables/{idx}"
    doc["tables"].append(
        {
            "self_ref": ref,
            "parent": {"$ref": "#/body"},
            "children": [],
            "content_layer": "body",
            "label": "table",
            "prov": [{"page_no": page_no, "bbox": bbox, "charspan": [0, 0]}],
            "captions": [],
            "references": [],
            "footnotes": [],
            "data": {
                "num_rows": num_rows,
                "num_cols": num_cols,
                "table_cells": cells,
            },
        }
    )
    doc["body"]["children"].append({"$ref": ref})


def _load_nemotron():
    global _nemotron_bundle
    if _nemotron_bundle is not None:
        return _nemotron_bundle
    with _nemotron_lock:
        if _nemotron_bundle is not None:
            return _nemotron_bundle
        import torch
        from transformers import AutoModel, AutoProcessor, GenerationConfig

        if torch.cuda.is_available():
            device = "cuda"
            dtype = torch.bfloat16
        else:
            device = "cpu"
            dtype = torch.float32
            threads = int(os.environ.get("TORCH_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "8")))
            torch.set_num_threads(max(1, threads))
        _log.info("Loading %s on %s (%s)...", NEMOTRON_MODEL_ID, device, dtype)
        t0 = time.perf_counter()
        model = (
            AutoModel.from_pretrained(NEMOTRON_MODEL_ID, trust_remote_code=True, dtype=dtype)
            .to(device)
            .eval()
        )
        processor = AutoProcessor.from_pretrained(NEMOTRON_MODEL_ID, trust_remote_code=True)
        generation = GenerationConfig.from_pretrained(NEMOTRON_MODEL_ID)
        generation.max_new_tokens = NEMOTRON_MAX_NEW_TOKENS
        _log.info("Loaded %s in %.1f ms", NEMOTRON_MODEL_ID, (time.perf_counter() - t0) * 1000)
        _nemotron_bundle = (model, processor, generation, device, dtype)
        return _nemotron_bundle


class _GreedyProbability:
    """Logits processor that records, per decoding step, the probability of the token greedy decoding picks."""

    def __init__(self) -> None:
        self.steps: list[Any] = []

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        self.steps.append(scores.float().softmax(dim=-1).amax(dim=-1))
        return scores


def _text_token_confidence(steps: list[Any], out_ids: Any, tokenizer: Any) -> list[float]:
    """Per sequence, the mean greedy-token probability over text tokens up to end-of-sequence;
    bbox and class tokens are left out. A sequence without text scores 0."""
    import torch

    if not steps:
        return [0.0] * len(out_ids)
    probs = torch.stack(steps, dim=1).cpu().tolist()
    generated = out_ids[:, -len(probs[0]) :].cpu().tolist()
    eos = tokenizer.eos_token_id
    result = []
    for row_ids, row_probs in zip(generated, probs):
        end = row_ids.index(eos) + 1 if eos in row_ids else len(row_ids)
        tokens = tokenizer.convert_ids_to_tokens(row_ids[:end])
        text = [p for t, p in zip(tokens, row_probs[:end]) if t and not _TAG_TOKEN_RE.match(t)]
        result.append(sum(text) / len(text) if text else 0.0)
    return result


def _nemotron_local_boxes(
    raw: str, rl: float, rt: float, rw: float, rh: float
) -> list[tuple[str, dict[str, Any]]]:
    boxes: list[tuple[str, dict[str, Any]]] = []
    for m in _NEMOTRON_BLOCK_RE.finditer(raw):
        body = m.group(3).strip()
        if not body:
            continue
        x0, y0, x1, y1 = float(m.group(1)), float(m.group(2)), float(m.group(4)), float(m.group(5))
        bbox = {
            "l": round(rl + x0 * rw, 2),
            "t": round(rt + y0 * rh, 2),
            "r": round(rl + x1 * rw, 2),
            "b": round(rt + y1 * rh, 2),
            "coord_origin": "TOPLEFT",
        }
        boxes.append((_strip_inline_bold(body), bbox))
    return boxes


def _run_nemotron_sync(
    filename: str,
    data: bytes,
    images_scale: float,
    vlm: dict[str, Any] | None = None,
    *,
    min_conf: float | None = None,
    page_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    import torch
    from PIL import Image
    from transformers import LogitsProcessorList

    pages = _render_file_pages(filename, data, images_scale, page_range=page_range)
    if not pages:
        return _document_payload(filename, _new_docling_doc(filename), [] if vlm is not None else None)
    natives = _low_dpi_rasters(data, page_range=page_range) if Path(filename).suffix.lower() == ".pdf" else {}
    model, processor, generation, device, dtype = _load_nemotron()
    canvas_h, canvas_w = processor.image_processor.final_size
    task_prompt = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"

    model_images: list[Any] = []
    regions: list[tuple[float, float, float, float]] = []
    for page_no, img, w_pt, h_pt in pages:
        native = natives.get(page_no)
        if native is None:
            model_images.append(img)
            regions.append((0.0, 0.0, w_pt, h_pt))
            continue
        raw_img, region = native
        s = min(canvas_w / raw_img.width, canvas_h / raw_img.height)
        model_images.append(
            raw_img.resize((max(1, round(raw_img.width * s)), max(1, round(raw_img.height * s))), Image.Resampling.LANCZOS)
        )
        regions.append(region)

    raws: list[str] = []
    confs: list[float] = []
    for start in range(0, len(model_images), NEMOTRON_BATCH_SIZE):
        batch = model_images[start : start + NEMOTRON_BATCH_SIZE]
        with _nemotron_lock:
            inputs = processor(
                images=batch, text=[task_prompt] * len(batch), return_tensors="pt", add_special_tokens=False
            )
            inputs = {
                k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device))
                for k, v in inputs.items()
            }
            recorder = _GreedyProbability() if vlm is not None else None
            extra = {"logits_processor": LogitsProcessorList([recorder])} if recorder else {}
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=generation, **extra)
            if device == "cuda":
                torch.cuda.synchronize()
            raws.extend(processor.batch_decode(out_ids, skip_special_tokens=False))
            if recorder:
                confs.extend(_text_token_confidence(recorder.steps, out_ids, processor.tokenizer))

    missed = _ndlocr_for_sparse_pages(pages, raws)
    vertical = {i: lines for i, lines in missed.items() if _mostly_vertical(lines)}
    threshold = HYBRID_NEMOTRON_MIN_CONF if min_conf is None else min_conf
    escalated: dict[int, str] = {}
    if vlm is not None:
        hard = sorted({i for i, conf in enumerate(confs) if conf < threshold} | set(missed))
        escalated = _vlm_transcribe(vlm, {pages[i][0]: pages[i][1] for i in hard})
    doc = _new_docling_doc(filename)
    for idx, ((page_no, img, w_pt, h_pt), raw, (rl, rt, rw, rh)) in enumerate(zip(pages, raws, regions)):
        doc["pages"][str(page_no)] = {"size": {"width": w_pt, "height": h_pt}, "page_no": page_no}
        if page_no in escalated:
            local_boxes = (
                _ndlocr_local_boxes(missed[idx], img.size, w_pt, h_pt)
                if idx in missed
                else _nemotron_local_boxes(raw, rl, rt, rw, rh)
            )
            _append_markdown(doc, escalated[page_no], page_no, w_pt, h_pt, img=img, local_boxes=local_boxes)
            continue
        if idx in vertical:
            _append_ndlocr_lines(doc, vertical[idx], page_no, img.size, w_pt, h_pt)
            continue

        matches = list(_NEMOTRON_BLOCK_RE.finditer(raw))
        if not matches:
            fallback = re.sub(r"<[^>]+>", "", raw).strip()
            if fallback:
                _append_text(
                    doc,
                    label="text",
                    text=_strip_inline_bold(fallback),
                    page_no=page_no,
                    bbox={"l": 0.0, "t": 0.0, "r": w_pt, "b": h_pt, "coord_origin": "TOPLEFT"},
                )
            continue

        for m in matches:
            x0, y0, body, x1, y1, cls = (
                float(m.group(1)),
                float(m.group(2)),
                m.group(3).strip(),
                float(m.group(4)),
                float(m.group(5)),
                m.group(6).strip(),
            )
            if not body:
                continue
            bbox = {
                "l": round(rl + x0 * rw, 2),
                "t": round(rt + y0 * rh, 2),
                "r": round(rl + x1 * rw, 2),
                "b": round(rt + y1 * rh, 2),
                "coord_origin": "TOPLEFT",
            }
            cls_low = cls.lower()
            if cls_low in ("page-header", "page-footer"):
                _append_text(
                    doc,
                    label=cls_low.replace("-", "_"),
                    text=_strip_inline_bold(body),
                    page_no=page_no,
                    bbox=bbox,
                    content_layer="furniture",
                )
            elif cls_low == "title":
                _append_text(
                    doc,
                    label="title",
                    text=_clean_heading_text(body),
                    page_no=page_no,
                    bbox=bbox,
                )
            elif cls_low == "section-header":
                _append_text(
                    doc,
                    label="section_header",
                    text=_clean_heading_text(body),
                    page_no=page_no,
                    bbox=bbox,
                    level=1,
                )
            elif cls_low == "table" or "\\begin{tabular}" in body:
                rows = _parse_latex_tabular(body) if "\\begin{tabular}" in body else _parse_markdown_table(body)
                if rows:
                    _append_table(doc, rows=rows, page_no=page_no, bbox=bbox)
                else:
                    _append_text(
                        doc,
                        label="text",
                        text=_strip_inline_bold(body),
                        page_no=page_no,
                        bbox=bbox,
                    )
            elif cls_low == "list-item":
                _append_text(
                    doc,
                    label="list_item",
                    text=_strip_inline_bold(body),
                    page_no=page_no,
                    bbox=bbox,
                )
            else:
                # Preserves Text, Caption, Footnote, Formula, and Picture text (e.g. full-page handwriting)
                _append_text(
                    doc,
                    label="text",
                    text=_strip_inline_bold(body),
                    page_no=page_no,
                    bbox=bbox,
                )

    return _document_payload(filename, doc, sorted(escalated) if vlm is not None else None)


def _document_payload(filename: str, doc: dict[str, Any], vlm_pages: list[int] | None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "document": {"filename": filename, "json_content": doc},
        "status": "success",
        "errors": [],
    }
    if vlm_pages is not None:
        payload["vlm_pages"] = sorted(vlm_pages)
    return payload


def _vlm_api_options(fields: dict[str, list[str]], engine: str = "hybrid") -> dict[str, Any]:
    if os.environ.get("DOCLING_SERVE_ENABLE_REMOTE_SERVICES", "").strip().lower() not in ("true", "1", "yes"):
        raise RuntimeError(f"{engine} sends pages to a remote model; set DOCLING_SERVE_ENABLE_REMOTE_SERVICES=true")
    raw = (fields.get("vlm_pipeline_model_api", [""])[0] or "").strip()
    options = json.loads(raw) if raw else {}
    if not isinstance(options, dict) or not options.get("url"):
        raise RuntimeError(
            f"{engine} needs vlm_pipeline_model_api with a url (DOCLING_VLM_API_URL / DOCLING_VLM_API_MODEL)"
        )
    return options


def _vlm_transcribe(options: dict[str, Any], images: dict[int, Any], *, strict: bool = False) -> dict[int, str]:
    """Markdown per page index from the OpenAI-compatible chat endpoint in `options`
    (the docling `vlm_pipeline_model_api` shape). When `strict` is False (hybrid),
    pages whose call fails are left out so local OCR text is kept; when True (vlm_api),
    any remote failure raises instead of emitting blank pages."""
    import base64
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    if not images:
        return {}
    headers = {"Content-Type": "application/json", **options.get("headers", {})}
    timeout = min(float(options.get("timeout", VLM_PAGE_TIMEOUT_CAP_SECS)), VLM_PAGE_TIMEOUT_CAP_SECS)
    base = dict(options.get("params", {}))
    if "temperature" in options:
        base["temperature"] = options["temperature"]

    def post_chat(payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            options["url"], data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())

    def transcribe(img: Any) -> str:
        scale = min(1.0, VLM_MAX_SIDE / max(img.size))
        if scale < 1.0:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)
        image_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        body = {
            **base,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": options.get("prompt", "")},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
        }
        try:
            data = post_chat(body)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read(512).decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            if exc.code in (400, 422) and "max_completion_tokens" in body and "max_tokens" not in body:
                fallback_body = dict(body)
                fallback_body["max_tokens"] = fallback_body.pop("max_completion_tokens")
                try:
                    data = post_chat(fallback_body)
                except urllib.error.HTTPError as retry_exc:
                    retry_body = ""
                    try:
                        retry_body = retry_exc.read(512).decode("utf-8", errors="replace").strip()
                    except Exception:
                        pass
                    raise RuntimeError(
                        f"HTTP {retry_exc.code}: {retry_body or retry_exc.reason}"
                    ) from retry_exc
            else:
                raise RuntimeError(f"HTTP {exc.code}: {err_body or exc.reason}") from exc
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("VLM response returned no choices")
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            _log.warning("Remote transcription hit the token limit; the page text may be cut short")
        content = choice.get("message", {}).get("content")
        if isinstance(content, list):
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        else:
            text = content or ""
        return text.strip()

    out: dict[int, str] = {}
    errors: list[tuple[int, Exception]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(options.get("concurrency", 4)))) as pool:
        futures = {i: pool.submit(transcribe, img) for i, img in images.items()}
        for page_no, future in futures.items():
            try:
                text = future.result()
            except Exception as exc:
                if strict:
                    errors.append((page_no, exc))
                else:
                    _log.warning("Page %d keeps its local text (remote transcription failed: %s)", page_no, exc)
                continue
            if text:
                out[page_no] = text
    if strict and errors:
        errors.sort(key=lambda pair: pair[0])
        summary = "; ".join(f"page {p}: {e}" for p, e in errors[:3])
        if len(errors) > 3:
            summary += f" (+{len(errors) - 3} more)"
        raise RuntimeError(f"VLM transcription failed ({len(errors)}/{len(images)} pages): {summary}")
    mode = "VLM API OCR" if strict else "Hybrid OCR"
    _log.info("%s: %d of %d pages transcribed remotely", mode, len(out), len(images))
    return out


def _run_vlm_api_sync(
    filename: str,
    data: bytes,
    images_scale: float,
    vlm: dict[str, Any],
    *,
    page_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    pages = _render_file_pages(filename, data, images_scale, page_range=page_range)
    if not pages:
        return _document_payload(filename, _new_docling_doc(filename), [])
    transcribed = _vlm_transcribe(vlm, {page_no: img for page_no, img, _, _ in pages}, strict=True)
    doc = _new_docling_doc(filename)
    for page_no, img, w_pt, h_pt in pages:
        doc["pages"][str(page_no)] = {"size": {"width": w_pt, "height": h_pt}, "page_no": page_no}
        if page_no in transcribed:
            _append_markdown(doc, transcribed[page_no], page_no, w_pt, h_pt, img=img)
    return _document_payload(filename, doc, sorted(transcribed))


_MATCH_CHAR_RE = re.compile(r"[\w\u3400-\u9fff\uf900-\ufaff]", re.UNICODE)


def _match_grams(text: str) -> set[str]:
    chars = "".join(_MATCH_CHAR_RE.findall(text.lower()))
    if len(chars) <= 2:
        return {chars} if chars else set()
    return {chars[i : i + 2] for i in range(len(chars) - 1)}


def _match_local_bbox(
    text: str,
    local_boxes: list[tuple[str, dict[str, Any]]] | None,
    w_pt: float,
    h_pt: float,
) -> dict[str, Any] | None:
    if not local_boxes:
        return None
    target_grams = _match_grams(text)
    if not target_grams:
        return None
    target_norm = "".join(_MATCH_CHAR_RE.findall(text.lower()))
    matched: list[dict[str, Any]] = []
    for local_text, box in local_boxes:
        if not isinstance(box, dict):
            continue
        local_norm = "".join(_MATCH_CHAR_RE.findall(local_text.lower()))
        if not local_norm:
            continue
        if len(local_norm) >= 2 and (local_norm in target_norm or target_norm in local_norm):
            matched.append(box)
            continue
        local_grams = _match_grams(local_text)
        if not local_grams:
            continue
        overlap = len(target_grams & local_grams) / min(len(target_grams), len(local_grams))
        if overlap >= 0.25:
            matched.append(box)
    if not matched:
        return None
    left = max(0.0, min(float(b["l"]) for b in matched))
    top = max(0.0, min(float(b["t"]) for b in matched))
    right = min(w_pt, max(float(b["r"]) for b in matched))
    bottom = min(h_pt, max(float(b["b"]) for b in matched))
    if right <= left or bottom <= top:
        return None
    return {
        "l": round(left, 2),
        "t": round(top, 2),
        "r": round(right, 2),
        "b": round(bottom, 2),
        "coord_origin": "TOPLEFT",
    }


def _detect_ink_bands(
    img: Any, w_pt: float, h_pt: float
) -> tuple[tuple[float, float, float, float], list[tuple[float, float]]]:
    """Return `(content_box_pt, vertical_ink_bands_pt)` by thresholding grayscale luminance."""
    full = (0.0, 0.0, w_pt, h_pt)
    if img is None or w_pt <= 0 or h_pt <= 0:
        return full, []
    try:
        from PIL import Image

        gray = img.convert("L")
        tw = min(240, max(1, gray.width))
        th = max(1, round(gray.height * (tw / max(1, gray.width))))
        if tw < gray.width:
            gray = gray.resize((tw, th), Image.Resampling.BILINEAR)
        raw = gray.tobytes()
        hist = [0] * 256
        for b in raw:
            hist[b] += 1
        target_p90 = int(len(raw) * 0.90)
        acc = 0
        bg = 255
        for val in range(256):
            acc += hist[val]
            if acc >= target_p90:
                bg = val
                break
        cutoff = bg - max(18, int(bg * 0.12))
        if cutoff <= 0:
            return full, []
        row_counts = [0] * th
        col_counts = [0] * tw
        total_ink = 0
        for y in range(th):
            row = raw[y * tw : (y + 1) * tw]
            rc = 0
            for x, px in enumerate(row):
                if px < cutoff:
                    rc += 1
                    col_counts[x] += 1
            row_counts[y] = rc
            total_ink += rc
        if total_ink < max(4, int(tw * th * 0.001)):
            return full, []
        min_row_px = max(1, int(tw * 0.005))
        min_col_px = max(1, int(th * 0.005))
        ys = [y for y, c in enumerate(row_counts) if c >= min_row_px]
        xs = [x for x, c in enumerate(col_counts) if c >= min_col_px]
        if not ys or not xs:
            return full, []
        sx = w_pt / tw
        sy = h_pt / th
        pad_x = w_pt * 0.015
        pad_y = h_pt * 0.015
        cl = max(0.0, xs[0] * sx - pad_x)
        cr = min(w_pt, (xs[-1] + 1) * sx + pad_x)
        ct = max(0.0, ys[0] * sy - pad_y)
        cb = min(h_pt, (ys[-1] + 1) * sy + pad_y)
        bands: list[tuple[float, float]] = []
        band_start: int | None = None
        gap = 0
        for y in range(ys[0], ys[-1] + 1):
            if row_counts[y] >= min_row_px:
                if band_start is None:
                    band_start = y
                gap = 0
            elif band_start is not None:
                gap += 1
                if gap >= 2:
                    bands.append((max(ct, band_start * sy), min(cb, (y - gap + 1) * sy)))
                    band_start = None
                    gap = 0
        if band_start is not None:
            bands.append((max(ct, band_start * sy), min(cb, (ys[-1] + 1) * sy)))
        return (cl, ct, cr, cb), bands
    except Exception:
        return full, []


def _proportional_band_bbox(
    start_ratio: float,
    end_ratio: float,
    content_box: tuple[float, float, float, float],
    bands: list[tuple[float, float]],
) -> dict[str, Any]:
    cl, ct, cr, cb = content_box
    ch = max(1.0, cb - ct)
    y0 = ct + start_ratio * ch
    y1 = ct + end_ratio * ch
    min_h = max(ch * 0.04, 8.0)
    if y1 - y0 < min_h:
        mid = (y0 + y1) / 2.0
        y0 = max(ct, mid - min_h / 2.0)
        y1 = min(cb, y0 + min_h)
    if bands:
        touching = [b for b in bands if b[1] >= y0 and b[0] <= y1]
        if touching:
            snapped_t = min(y0, touching[0][0])
            snapped_b = max(y1, touching[-1][1])
            if (snapped_b - snapped_t) <= max((y1 - y0) * 2.2, ch * 0.35):
                y0, y1 = snapped_t, snapped_b
    return {
        "l": round(cl, 2),
        "t": round(max(ct, y0), 2),
        "r": round(cr, 2),
        "b": round(min(cb, max(y1, y0 + 1.0)), 2),
        "coord_origin": "TOPLEFT",
    }


def _append_markdown(
    doc: dict[str, Any],
    markdown: str,
    page_no: int,
    w_pt: float,
    h_pt: float,
    *,
    img: Any = None,
    local_boxes: list[tuple[str, dict[str, Any]]] | None = None,
) -> None:
    """Append a page transcribed as Markdown using matched local OCR bboxes when available,
    falling back to margin-trimmed proportional ink-band bboxes."""
    text = re.sub(r"^```[\w-]*\n|\n?```$", "", markdown.strip())
    items: list[tuple[str, Any, str, int]] = []
    paragraph: list[str] = []
    table: list[str] = []

    def flush() -> None:
        if table:
            rows = _parse_markdown_table("\n".join(table))
            if rows:
                flat = " ".join(" ".join(r) for r in rows)
                items.append(("table", rows, flat, max(2, len(rows) * 2)))
            table.clear()
        if paragraph:
            joined = _strip_inline_bold("\n".join(paragraph))
            items.append(("text", joined, joined, max(1, len(paragraph))))
            paragraph.clear()

    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|"):
            if paragraph:
                flush()
            table.append(s)
            continue
        heading = _MD_HEADING_RE.fullmatch(s)
        item = _MD_LIST_RE.fullmatch(s)
        if table or not s or heading or item:
            flush()
        if heading:
            cleaned = _clean_heading_text(heading.group(2))
            items.append(("section_header", (len(heading.group(1)), cleaned), cleaned, 1))
        elif item:
            cleaned = _strip_inline_bold(item.group(1))
            items.append(("list_item", cleaned, cleaned, 1))
        elif s:
            paragraph.append(s)
    flush()
    if not items:
        return

    content_box, bands = _detect_ink_bands(img, w_pt, h_pt)
    total_weight = sum(w for _, _, _, w in items) or 1
    cursor = 0
    for kind, payload, match_text, weight in items:
        start_ratio = cursor / total_weight
        cursor += weight
        end_ratio = cursor / total_weight
        bbox = _match_local_bbox(match_text, local_boxes, w_pt, h_pt)
        if bbox is None:
            bbox = _proportional_band_bbox(start_ratio, end_ratio, content_box, bands)
        if kind == "table":
            _append_table(doc, rows=payload, page_no=page_no, bbox=bbox)
        elif kind == "section_header":
            level, title = payload
            _append_text(doc, label="section_header", text=title, page_no=page_no, bbox=bbox, level=level)
        elif kind == "list_item":
            _append_text(doc, label="list_item", text=payload, page_no=page_no, bbox=bbox)
        else:
            _append_text(doc, label="text", text=payload, page_no=page_no, bbox=bbox)


def _run_tesseract_best_sync(
    filename: str,
    data: bytes,
    ocr_langs: list[str],
    force_ocr: bool,
    do_table_structure: bool,
    table_mode: str,
    *,
    page_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    from docling.datamodel.base_models import DocumentStream, InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TableFormerMode,
        TableStructureOptions,
        TesseractCliOcrOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    if not TESSDATA_BEST_DIR.is_dir():
        raise RuntimeError(f"tessdata_best directory not found at {TESSDATA_BEST_DIR}")

    langs = [l.strip() for l in ocr_langs if l.strip()] or ["chi_tra", "eng"]
    key = (tuple(langs), bool(force_ocr), bool(do_table_structure), table_mode)
    with _tess_best_lock:
        converter = _tess_best_converters.get(key)
        if converter is None:
            artifacts = os.environ.get("DOCLING_SERVE_ARTIFACTS_PATH")
            opts = PdfPipelineOptions(
                artifacts_path=Path(artifacts) if artifacts else None,
                do_ocr=True,
                ocr_options=TesseractCliOcrOptions(
                    lang=langs,
                    path=str(TESSDATA_BEST_DIR),
                    force_full_page_ocr=force_ocr,
                ),
                do_table_structure=do_table_structure,
                table_structure_options=TableStructureOptions(
                    mode=TableFormerMode.FAST if table_mode == "fast" else TableFormerMode.ACCURATE
                ),
            )
            converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
            )
            _tess_best_converters[key] = converter

    stream = DocumentStream(name=filename, stream=io.BytesIO(data))
    result = converter.convert(stream, page_range=page_range) if page_range is not None else converter.convert(stream)
    return {
        "document": {
            "filename": filename,
            "json_content": result.document.export_to_dict(),
        },
        "status": "success",
        "errors": [],
    }


def _ndlocr_exe() -> str | None:
    for candidate in (
        os.environ.get("NDLOCR_LITE_BIN", "").strip(),
        shutil.which("ndlocr-lite") or "",
        "/opt/ndlocr-venv/bin/ndlocr-lite",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


# (text, pixel box, is_vertical, recognition confidence)
_NdlLine = tuple[str, tuple[float, float, float, float] | None, bool, float]


def _ndlocr_page_lines(out_dir: Path, stem: str) -> list[_NdlLine]:
    lines: list[_NdlLine] = []
    json_path = out_dir / f"{stem}.json"
    if json_path.is_file():
        try:
            parsed = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
            contents = parsed.get("contents") if isinstance(parsed, dict) else parsed
            entries = contents[0] if isinstance(contents, list) and contents and isinstance(contents[0], list) else (contents or [])
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                text = str(entry.get("text", "")).strip().translate(_JP_TO_TC)
                if not text:
                    continue
                bb = entry.get("boundingBox")
                box = None
                if isinstance(bb, list) and len(bb) == 4 and all(isinstance(pt, list) and len(pt) == 2 for pt in bb):
                    xs = [float(pt[0]) for pt in bb]
                    ys = [float(pt[1]) for pt in bb]
                    box = (min(xs), min(ys), max(xs), max(ys))
                lines.append(
                    (text, box, str(entry.get("isVertical", "")).lower() == "true", float(entry.get("confidence") or 0.0))
                )
        except Exception as exc:
            _log.warning("ndlocr-lite JSON parse fallback on %s: %s", stem, exc)
    txt_path = out_dir / f"{stem}.txt"
    if not lines and txt_path.is_file():
        txt = txt_path.read_text(encoding="utf-8", errors="replace").strip().translate(_JP_TO_TC)
        if txt:
            lines.append((txt, None, False, 0.0))
    return lines


def _ndlocr_read(images: list[Any]) -> list[list[_NdlLine]]:
    """One NDLOCR-Lite run over the page images; the recognised lines of each page."""
    exe = _ndlocr_exe()
    if not exe:
        raise RuntimeError("ndlocr-lite is not installed in this container image")
    with tempfile.TemporaryDirectory(prefix="ndlocr_") as tmpdir:
        in_dir = Path(tmpdir) / "in"
        out_dir = Path(tmpdir) / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        stems = [f"page_{idx:04d}" for idx in range(1, len(images) + 1)]
        for stem, img in zip(stems, images):
            img.save(in_dir / f"{stem}.png")
        cp = subprocess.run(
            [exe, "--sourcedir", str(in_dir), "--output", str(out_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"ndlocr-lite failed ({cp.returncode}): {cp.stderr[:400]}")
        return [_ndlocr_page_lines(out_dir, stem) for stem in stems]


def _append_ndlocr_lines(
    doc: dict[str, Any],
    lines: list[_NdlLine],
    page_no: int,
    img_size: tuple[int, int],
    w_pt: float,
    h_pt: float,
) -> None:
    sx = w_pt / max(1, img_size[0])
    sy = h_pt / max(1, img_size[1])
    for text, box, *_ in lines:
        if box is None:
            bbox = {"l": 0.0, "t": 0.0, "r": w_pt, "b": h_pt, "coord_origin": "TOPLEFT"}
        else:
            bbox = {
                "l": round(box[0] * sx, 2),
                "t": round(box[1] * sy, 2),
                "r": round(box[2] * sx, 2),
                "b": round(box[3] * sy, 2),
                "coord_origin": "TOPLEFT",
            }
        _append_text(doc, label="text", text=text, page_no=page_no, bbox=bbox)


def _mostly_vertical(lines: list[_NdlLine]) -> bool:
    total = sum(len(t) for t, *_ in lines)
    return 2 * sum(len(t) for t, _, is_vertical, _ in lines if is_vertical) >= total


def _ndlocr_confidence(lines: list[_NdlLine]) -> float:
    """Character-weighted mean line confidence; 0 for a page with no text."""
    total = sum(len(t) for t, *_ in lines)
    return sum(len(t) * conf for t, _, _, conf in lines) / total if total else 0.0


def _ndlocr_local_boxes(
    lines: list[_NdlLine], img_size: tuple[int, int], w_pt: float, h_pt: float
) -> list[tuple[str, dict[str, Any]]]:
    sx = w_pt / max(1, img_size[0])
    sy = h_pt / max(1, img_size[1])
    out: list[tuple[str, dict[str, Any]]] = []
    for text, box, *_ in lines:
        if box is None:
            continue
        out.append(
            (
                text,
                {
                    "l": round(box[0] * sx, 2),
                    "t": round(box[1] * sy, 2),
                    "r": round(box[2] * sx, 2),
                    "b": round(box[3] * sy, 2),
                    "coord_origin": "TOPLEFT",
                },
            )
        )
    return out


def _ndlocr_for_sparse_pages(
    pages: list[tuple[int, Any, float, float]], raws: list[str]
) -> dict[int, list[_NdlLine]]:
    """NDLOCR-Lite lines for pages where Nemotron returned little text and NDLOCR-Lite reads more,
    as happens on vertical writing, which Nemotron does not read."""
    sparse = [
        i for i, raw in enumerate(raws) if len(re.sub(r"<[^>]+>", "", raw).strip()) < NEMOTRON_SPARSE_CHARS
    ]
    if not sparse or not _ndlocr_exe():
        return {}
    try:
        read = _ndlocr_read([pages[i][1] for i in sparse])
    except Exception as exc:
        _log.warning("NDLOCR-Lite second read skipped: %s", exc)
        return {}
    return {
        i: lines
        for i, lines in zip(sparse, read)
        if sum(len(t) for t, *_ in lines) > len(re.sub(r"<[^>]+>", "", raws[i]).strip())
    }


def _run_ndlocr_lite_sync(
    filename: str,
    data: bytes,
    images_scale: float,
    vlm: dict[str, Any] | None = None,
    *,
    min_conf: float | None = None,
    page_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    pages = _render_file_pages(filename, data, images_scale, page_range=page_range)
    if not pages:
        return _document_payload(filename, _new_docling_doc(filename), [] if vlm is not None else None)
    reads = _ndlocr_read([p[1] for p in pages])
    threshold = HYBRID_NDLOCR_MIN_CONF if min_conf is None else min_conf
    escalated: dict[int, str] = {}
    if vlm is not None:
        hard = {
            pages[i][0]: pages[i][1]
            for i, lines in enumerate(reads)
            if _ndlocr_confidence(lines) < threshold
        }
        escalated = _vlm_transcribe(vlm, hard)
    doc = _new_docling_doc(filename)
    for (page_no, img, w_pt, h_pt), lines in zip(pages, reads):
        doc["pages"][str(page_no)] = {"size": {"width": w_pt, "height": h_pt}, "page_no": page_no}
        if page_no in escalated:
            local_boxes = _ndlocr_local_boxes(lines, img.size, w_pt, h_pt)
            _append_markdown(doc, escalated[page_no], page_no, w_pt, h_pt, img=img, local_boxes=local_boxes)
        else:
            _append_ndlocr_lines(doc, lines, page_no, img.size, w_pt, h_pt)
    return _document_payload(filename, doc, sorted(escalated) if vlm is not None else None)


def _available_engines() -> list[str]:
    engines: list[str] = []
    if shutil.which("tesseract"):
        engines.append("tesseract")
        if TESSDATA_BEST_DIR.is_dir():
            engines.append("tesseract_best")
        engines.append("tesserocr")
    try:
        import timm  # noqa: F401
        import transformers  # noqa: F401

        engines.append("nemotron_parse")
    except Exception:
        pass
    if _ndlocr_exe():
        engines.append("ndlocr_lite")
    try:
        import easyocr  # noqa: F401

        engines.append("easyocr")
    except Exception:
        pass
    engines.extend(["granite_docling", "granite_vision", "smoldocling", "vlm_api"])
    if "ndlocr_lite" in engines or ("nemotron_parse" in engines and _device_label() == "cuda"):
        engines.append("hybrid")
    return engines


def _device_label() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _create_wrapped_app():
    from docling_serve.app import create_app as create_docling_app

    docling_app = create_docling_app()

    async def gateway_asgi(scope, receive, send):
        if scope["type"] != "http":
            await docling_app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()

        if method == "GET" and path == "/health":
            resp = JSONResponse(
                {
                    "status": "ok",
                    "device": _device_label(),
                    "engines": _available_engines(),
                }
            )
            await resp(scope, receive, send)
            return

        if method == "POST" and path == "/v1/convert/file":
            chunks: list[bytes] = []
            while True:
                msg = await receive()
                if msg["type"] == "http.request":
                    body_part = msg.get("body", b"")
                    if body_part:
                        chunks.append(body_part)
                    if not msg.get("more_body", False):
                        break
                elif msg["type"] == "http.disconnect":
                    return
            raw_body = b"".join(chunks)

            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
            expected_key = os.environ.get("DOCLING_SERVE_API_KEY", "").strip()
            if expected_key:
                provided_key = headers.get("x-api-key", "").strip()
                if not hmac.compare_digest(provided_key, expected_key):
                    resp = JSONResponse({"detail": "Invalid API key"}, status_code=401)
                    await resp(scope, receive, send)
                    return
            content_type = headers.get("content-type", "")
            fields, files = _parse_multipart(content_type, raw_body)

            violation = _check_compliance(fields)
            if violation:
                resp = JSONResponse(
                    {"status": "failure", "errors": [{"error_message": violation}]},
                    status_code=400,
                )
                await resp(scope, receive, send)
                return

            pipeline = (fields.get("pipeline", ["standard"])[0] or "standard").strip().lower()
            do_ocr = (fields.get("do_ocr", ["true"])[0] or "true").strip().lower() not in ("false", "0", "no")
            engine = (fields.get("ocr_engine", [""])[0] or "").strip().lower()

            if pipeline != "vlm" and do_ocr and engine in CUSTOM_ENGINES and files:
                filename, file_bytes = files[0]
                ext = Path(filename).suffix.lower()
                if ext in (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"):
                    try:
                        scale_raw = (fields.get("images_scale", ["2.0"])[0] or "2.0").strip()
                        try:
                            images_scale = float(scale_raw)
                        except ValueError:
                            images_scale = 2.0
                        force_ocr = (fields.get("force_ocr", ["false"])[0] or "false").strip().lower() in ("true", "1", "yes")
                        do_table = (fields.get("do_table_structure", ["true"])[0] or "true").strip().lower() not in ("false", "0", "no")
                        table_mode = (fields.get("table_mode", ["accurate"])[0] or "accurate").strip().lower()
                        ocr_lang = fields.get("ocr_lang", [])
                        page_range = _parse_page_range(fields)
                        hybrid_min_conf = _parse_hybrid_min_conf(fields)

                        t0 = time.perf_counter()
                        if engine == "nemotron_parse":
                            payload = await asyncio.to_thread(
                                _run_nemotron_sync, filename, file_bytes, images_scale, page_range=page_range
                            )
                        elif engine == "tesseract_best":
                            payload = await asyncio.to_thread(
                                _run_tesseract_best_sync,
                                filename,
                                file_bytes,
                                ocr_lang,
                                force_ocr,
                                do_table,
                                table_mode,
                                page_range=page_range,
                            )
                        elif engine == "ndlocr_lite":
                            payload = await asyncio.to_thread(
                                _run_ndlocr_lite_sync, filename, file_bytes, images_scale, page_range=page_range
                            )
                        elif engine == "hybrid":
                            vlm = _vlm_api_options(fields, "hybrid")
                            local = _run_nemotron_sync if _device_label() == "cuda" else _run_ndlocr_lite_sync
                            payload = await asyncio.to_thread(
                                local,
                                filename,
                                file_bytes,
                                images_scale,
                                vlm,
                                min_conf=hybrid_min_conf,
                                page_range=page_range,
                            )
                        elif engine == "vlm_api":
                            vlm = _vlm_api_options(fields, "vlm_api")
                            payload = await asyncio.to_thread(
                                _run_vlm_api_sync,
                                filename,
                                file_bytes,
                                images_scale,
                                vlm,
                                page_range=page_range,
                            )
                        else:
                            raise RuntimeError(f"unsupported custom engine: {engine}")

                        payload["processing_time"] = round(time.perf_counter() - t0, 3)
                        payload["ocr_engine"] = engine
                        resp = JSONResponse(payload, status_code=200)
                        await resp(scope, receive, send)
                        return
                    except Exception as exc:
                        _log.exception("Custom OCR engine %s failed on %s", engine, filename)
                        gc.collect()
                        resp = JSONResponse(
                            {
                                "document": {"filename": filename, "json_content": None},
                                "status": "failure",
                                "errors": [{"error_message": f"{engine} error: {exc}"}],
                            },
                            status_code=200,
                        )
                        await resp(scope, receive, send)
                        return

            # Replay exact raw bytes to official docling-serve ASGI app
            sent = False

            async def replay_receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                return {"type": "http.disconnect"}

            await docling_app(scope, replay_receive, send)
            return

        await docling_app(scope, receive, send)

    return gateway_asgi


app = _create_wrapped_app()
