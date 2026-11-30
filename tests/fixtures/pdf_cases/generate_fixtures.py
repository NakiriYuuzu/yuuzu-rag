#!/usr/bin/env python3
"""Generate 4 distinct enterprise Traditional Chinese PDF test fixtures:

1. 01_電子檔_企業財務報銷規範.pdf   (Digital PDF: embedded TrueType text + vector table)
2. 02_掃描檔_採購退換貨SOP.pdf     (Scanned PDF: 200 DPI flatbed scan, skew + grain + contrast)
3. 03_拍照檔_資訊設備領用單.pdf     (Photo PDF: smartphone shot, perspective warp + shadow + desk margin + JPEG)
4. 04_手寫檔_主管會議交辦紀錄.pdf   (Handwritten PDF: ruled notebook + blue pen + per-char jitter/tilt)

All 4 cases carry deterministic seeds, ground-truth text, key facts, and evaluation queries
saved to `manifest.json` so both automated OCR/RAG tests and manual UI uploads can reuse them.
"""

from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

OUT_DIR = Path(__file__).resolve().parent


def find_font(candidates: list[tuple[str, int]]) -> tuple[str, int]:
    for path, idx in candidates:
        if Path(path).is_file():
            return path, idx
    raise FileNotFoundError(f"None of the candidate fonts exist: {candidates}")


def build_digital_pdf(out_path: Path) -> dict:
    font_path, font_idx = find_font(
        [
            (r"C:\Windows\Fonts\msjh.ttc", 0),
            (r"C:\Windows\Fonts\mingliu.ttc", 0),
        ]
    )
    pdfmetrics.registerFont(TTFont("TCRegular", font_path, subfontIndex=font_idx))
    bold_path, bold_idx = find_font(
        [
            (r"C:\Windows\Fonts\msjhbd.ttc", 0),
            (font_path, font_idx),
        ]
    )
    pdfmetrics.registerFont(TTFont("TCBold", bold_path, subfontIndex=bold_idx))

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)

    # Page 1
    c.setFont("TCBold", 17)
    c.drawString(52, 782, "2026 企業財務報銷規範（電子檔）")
    c.setFont("TCRegular", 11)
    c.drawString(52, 756, "文件編號：FIN-2026-01　｜　生效日期：2026-01-01　｜　適用部門：全體員工與財務部")

    c.setFont("TCBold", 13)
    c.drawString(52, 720, "第一章 國內差旅與報銷期限")
    c.setFont("TCRegular", 11)
    p1_lines = [
        "1. 國內差旅住宿費上限為每日新台幣 3,500 元，交通費檢據核實報銷。",
        "2. 報銷單須於費用發生後 14 個工作日內透過 ERP 系統提交，並檢附統一發票。",
        "3. 單筆超過新台幣 50,000 元之採購報銷，須由部門主管與財務長雙簽核准。",
        "4. 跨部門專案費用須註明專案代碼 PRJ-2026-AI，未註明者財務部退件補件。",
    ]
    y = 692
    for line in p1_lines:
        c.drawString(52, y, line)
        y -= 24

    # Vector table on Page 1
    c.setFont("TCBold", 12)
    c.drawString(52, 570, "費用核決權限表")
    rows = [
        ("費用項目", "上限金額", "核決層級"),
        ("國內住宿費", "每日 3,500 元", "部門主管"),
        ("專案採購費", "逾 50,000 元", "財務長雙簽"),
        ("交際餐費", "每人 1,200 元", "處級主管"),
    ]
    tx, ty = 52, 550
    col_w = [150, 160, 170]
    row_h = 26
    for r_idx, row in enumerate(rows):
        ry = ty - r_idx * row_h
        for c_idx, cell in enumerate(row):
            cx = tx + sum(col_w[:c_idx])
            c.setStrokeColor(colors.HexColor("#334155"))
            c.rect(cx, ry - row_h, col_w[c_idx], row_h, stroke=1, fill=0)
            c.setFont("TCBold" if r_idx == 0 else "TCRegular", 10.5)
            c.drawString(cx + 8, ry - row_h + 8, cell)
    c.showPage()

    # Page 2
    c.setFont("TCBold", 13)
    c.drawString(52, 780, "第二章 發票稽核與撥款時程")
    c.setFont("TCRegular", 11)
    p2_lines = [
        "1. 電子發票須加註公司統一編號 24681357，遺失發票須填寫遺失切結書。",
        "2. 每月 10 日與 25 日為固定撥款日，審核通過之報銷單於最近一期匯入薪資帳戶。",
    ]
    y = 750
    for line in p2_lines:
        c.drawString(52, y, line)
        y -= 24
    c.showPage()
    c.save()

    out_path.write_bytes(buf.getvalue())
    return {
        "id": "digital",
        "type_zh": "電子檔 PDF",
        "filename": out_path.name,
        "kb_id": "kb-pdf-cases",
        "acl_groups": ["finance", "all"],
        "has_text_layer": True,
        "expected_fast_path": True,
        "query": "國內差旅住宿費上限與報銷期限是多少？超過多少錢需要財務長雙簽？",
        "key_facts": ["FIN-2026-01", "3,500", "14", "50,000", "財務長", "PRJ-2026-AI", "24681357"],
        "ground_truth_text": "\n".join(p1_lines + p2_lines),
    }


def save_image_as_pdf(img: Image.Image, out_path: Path, jpeg_quality: int | None = None) -> None:
    rgb = img.convert("RGB")
    if jpeg_quality is not None:
        # Bake realistic camera JPEG compression artifacts into the raster before embedding in PDF
        jbuf = io.BytesIO()
        rgb.save(jbuf, format="JPEG", quality=jpeg_quality, subsampling=2)
        jbuf.seek(0)
        rgb = Image.open(jbuf).convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PDF", resolution=200.0)
    out_path.write_bytes(buf.getvalue())


def build_scanned_pdf(out_path: Path) -> dict:
    rng = np.random.default_rng(202602)
    font_path, _ = find_font([(r"C:\Windows\Fonts\msjh.ttc", 0), (r"C:\Windows\Fonts\mingliu.ttc", 0)])
    bold_path, _ = find_font([(r"C:\Windows\Fonts\msjhbd.ttc", 0), (font_path, 0)])

    w, h = 1654, 2339  # A4 @ 200 DPI
    img = Image.new("RGB", (w, h), (247, 246, 241))
    draw = ImageDraw.Draw(img)

    f_title = ImageFont.truetype(bold_path, 58)
    f_head = ImageFont.truetype(bold_path, 44)
    f_body = ImageFont.truetype(font_path, 38)

    # Subtle scan header divider
    draw.text((130, 120), "企業採購退換貨與保固作業規範", fill=(20, 20, 20), font=f_title)
    draw.line([(130, 202), (w - 130, 202)], fill=(60, 60, 60), width=4)
    draw.text((130, 235), "表單編號：RMA-2026-SCAN　　版本：2.1（紙本掃描歸檔）", fill=(35, 35, 35), font=f_body)

    draw.text((130, 330), "一、退換貨辦理條件", fill=(20, 20, 20), font=f_head)
    lines = [
        "1. 採購貨品若規格不符或瑕疵，須於收到貨品三十日內申請退換貨。",
        "2. 辦理時須填具表單 RMA-2026-SCAN，並檢附原始發票與品管檢驗單。",
        "3. 財務部收到退貨簽收單後，於七個工作日內完成原路徑退款。",
        "4. 本頁為平台式掃描器 200 DPI 影像檔，不含內嵌文字層。",
    ]
    y = 408
    for line in lines:
        draw.text((130, y), line, fill=(28, 28, 28), font=f_body)
        y += 66

    draw.text((130, 710), "二、料號退換貨天數對照表", fill=(20, 20, 20), font=f_head)
    tx, ty = 130, 788
    col_w = [430, 320, 560]
    row_h = 86
    rows = [
        ("料號代碼", "退貨期限", "適用說明"),
        ("SKU-ALPHA", "30 日", "標準零件，須附原始發票"),
        ("SKU-BETA", "14 日", "耗材品項，拆封後不退貨"),
        ("SKU-GAMMA", "60 日", "專案保固，須品管單簽認"),
    ]
    for r_idx, row in enumerate(rows):
        ry = ty + r_idx * row_h
        for c_idx, cell in enumerate(row):
            cx = tx + sum(col_w[:c_idx])
            draw.rectangle([cx, ry, cx + col_w[c_idx], ry + row_h], outline=(35, 35, 35), width=3)
            draw.text((cx + 22, ry + 20), cell, fill=(25, 25, 25), font=f_head if r_idx == 0 else f_body)

    # Flatbed scanner artifacts: slight 1.0 deg skew + subtle paper noise + slight scanner margin shade
    img = img.rotate(-1.0, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(236, 235, 229))
    arr = np.asarray(img, dtype=np.float32)
    noise = rng.normal(0.0, 5.5, arr.shape).astype(np.float32)
    # Subtle scanner gutter shadow along left edge
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    gutter = np.where(xs < 0.04, 0.86 + 3.5 * xs, 1.0)[None, :, None]
    arr = np.clip((arr + noise) * gutter, 0, 255).astype(np.uint8)
    scanned = Image.fromarray(arr)

    save_image_as_pdf(scanned, out_path, jpeg_quality=None)
    return {
        "id": "scanned",
        "type_zh": "掃描 PDF",
        "filename": out_path.name,
        "kb_id": "kb-pdf-cases",
        "acl_groups": ["finance", "all"],
        "has_text_layer": False,
        "expected_fast_path": False,
        "query": "採購退換貨表單編號是什麼？SKU-ALPHA 與 SKU-BETA 退貨期限各幾天？",
        "key_facts": ["RMA-2026-SCAN", "三十日", "發票", "七個工作日", "SKU-ALPHA", "30", "SKU-BETA", "14", "SKU-GAMMA", "60"],
        "ground_truth_text": "\n".join(lines),
    }


def _find_perspective_coeffs(src_pts: list[tuple[float, float]], dst_pts: list[tuple[float, float]]) -> list[float]:
    """Compute PIL PERSPECTIVE 8 coefficients mapping dst -> src."""
    matrix = []
    for (x_s, y_s), (x_d, y_d) in zip(src_pts, dst_pts):
        matrix.append([x_d, y_d, 1, 0, 0, 0, -x_s * x_d, -x_s * y_d])
        matrix.append([0, 0, 0, x_d, y_d, 1, -y_s * x_d, -y_s * y_d])
    a = np.array(matrix, dtype=np.float64)
    b = np.array([c for pt in src_pts for c in pt], dtype=np.float64)
    return np.linalg.solve(a, b).tolist()


def build_photo_pdf(out_path: Path) -> dict:
    rng = np.random.default_rng(202603)
    font_path, _ = find_font([(r"C:\Windows\Fonts\msjh.ttc", 0), (r"C:\Windows\Fonts\mingliu.ttc", 0)])
    bold_path, _ = find_font([(r"C:\Windows\Fonts\msjhbd.ttc", 0), (font_path, 0)])

    w, h = 1654, 2339
    paper = Image.new("RGB", (w, h), (252, 249, 242))
    draw = ImageDraw.Draw(paper)

    f_title = ImageFont.truetype(bold_path, 60)
    f_head = ImageFont.truetype(bold_path, 46)
    f_body = ImageFont.truetype(font_path, 42)

    draw.text((150, 150), "資訊設備領用與歸還管理辦法", fill=(26, 26, 30), font=f_title)
    draw.rectangle([150, 235, w - 150, 241], fill=(40, 50, 70))
    draw.text((150, 275), "表單編號：IT-ASSET-2026　　保管單位：資訊安全中心", fill=(40, 40, 46), font=f_body)

    draw.text((150, 390), "一、設備配發與通報規定", fill=(25, 25, 30), font=f_head)
    lines = [
        "1. 公司配發筆記型電腦保固年限為三年，均已啟用硬碟加密。",
        "2. 設備若不慎遺失或遭竊，須於 24 小時內通報資訊安全中心。",
        "3. 資安中心緊急聯絡分機為 8899，並同步通知直屬主管。",
        "4. 員工辦理離職前 3 個工作日，須歸還筆電、充電器與門禁卡。",
        "5. 嚴禁私自安裝未授權軟體或關閉防毒防護機制。",
    ]
    y = 478
    for line in lines:
        draw.text((150, y), line, fill=(30, 30, 36), font=f_body)
        y += 82

    # Subtle boxed summary
    draw.rectangle([150, 960, w - 150, 1210], outline=(60, 70, 90), width=4)
    draw.text((185, 995), "緊急聯絡資訊（手機翻拍留存）", fill=(30, 40, 60), font=f_head)
    draw.text((185, 1070), "資安中心分機：8899　｜　服務信箱：sec@company.local", fill=(35, 35, 42), font=f_body)
    draw.text((185, 1135), "離職歸還窗口：總部 5 樓資產管理室（週一至週五）", fill=(35, 35, 42), font=f_body)

    # Place paper inside a dark desk canvas with subtle smartphone perspective trapezoid tilt
    canvas_img = Image.new("RGB", (w, h), (72, 62, 54))
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [
        (78, 52),       # top-left pulled inward (phone tilted forward slightly)
        (w - 64, 72),   # top-right slightly lower
        (w - 28, h - 44),
        (36, h - 62),
    ]
    coeffs = _find_perspective_coeffs(src, dst)
    warped = paper.transform((w, h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC)
    mask = Image.new("L", (w, h), 255).transform(
        (w, h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BILINEAR
    )
    canvas_img.paste(warped, (0, 0), mask)

    # Apply realistic smartphone camera effects:
    # 1) Slight lens softness
    photo = canvas_img.filter(ImageFilter.GaussianBlur(radius=0.55))
    arr = np.asarray(photo, dtype=np.float32)

    # 2) Uneven overhead lamp lighting + subtle bottom-right phone shadow gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w) - 0.38
    ny = (yy / h) - 0.32
    dist2 = nx * nx + ny * ny
    illum = np.clip(1.04 - 0.24 * dist2, 0.76, 1.05)[:, :, None]
    # Warm indoor tint + sensor ISO noise
    tint = np.array([1.01, 0.995, 0.965], dtype=np.float32)[None, None, :]
    noise = rng.normal(0.0, 4.5, arr.shape).astype(np.float32)
    arr = np.clip(arr * illum * tint + noise, 0, 255).astype(np.uint8)
    photo = Image.fromarray(arr)

    save_image_as_pdf(photo, out_path, jpeg_quality=76)
    return {
        "id": "photo",
        "type_zh": "拍照 PDF",
        "filename": out_path.name,
        "kb_id": "kb-pdf-cases",
        "acl_groups": ["engineering", "all"],
        "has_text_layer": False,
        "expected_fast_path": False,
        "query": "公司筆電遺失要多久內通報資安中心？分機幾號？離職前幾天歸還？",
        "key_facts": ["IT-ASSET-2026", "三年", "24", "8899", "3", "門禁卡"],
        "ground_truth_text": "\n".join(lines),
    }


def _draw_handwritten_line(
    canvas_img: Image.Image,
    x: int,
    y: int,
    text: str,
    zh_font: ImageFont.FreeTypeFont,
    en_font: ImageFont.FreeTypeFont,
    rng: random.Random,
    ink_rgb: tuple[int, int, int] = (24, 52, 108),
) -> None:
    cursor_x = float(x)
    zh_ascent, zh_descent = zh_font.getmetrics()
    en_ascent, en_descent = en_font.getmetrics()
    line_ascent = max(zh_ascent, en_ascent)
    line_height = line_ascent + max(zh_descent, en_descent)
    pad = 24

    for ch in text:
        if ch == " ":
            cursor_x += 22 + rng.uniform(-2.0, 3.0)
            continue
        if ch == "　":
            cursor_x += 48 + rng.uniform(-3.0, 4.0)
            continue
        is_ascii = ord(ch) < 128
        font = en_font if is_ascii else zh_font
        ascent, _ = font.getmetrics()
        advance = font.getlength(ch)
        cell_w = max(int(math.ceil(advance)) + pad * 2, 64)
        cell_h = line_height + pad * 2
        glyph = Image.new("RGBA", (cell_w, cell_h), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glyph)
        # Subtle ink pressure variation per character
        delta = rng.randint(-12, 14)
        color = (
            max(0, min(255, ink_rgb[0] + delta)),
            max(0, min(255, ink_rgb[1] + delta)),
            max(0, min(255, ink_rgb[2] + delta)),
            rng.randint(218, 248),
        )
        # Anchor every character on the shared baseline so '.', ',', '-' sit naturally
        top_offset = pad + (line_ascent - ascent)
        gdraw.text((pad, top_offset), ch, fill=color, font=font)
        # Organic handwriting tilt and vertical baseline drift
        angle = rng.uniform(-2.8, 2.8)
        glyph = glyph.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
        jy = rng.uniform(-2.6, 2.6)
        canvas_img.alpha_composite(
            glyph,
            (int(round(cursor_x - pad)), int(round(y + jy - pad))),
        )
        cursor_x += advance + rng.uniform(3.0, 7.5)


def build_handwritten_pdf(out_path: Path) -> dict:
    py_rng = random.Random(202604)
    np_rng = np.random.default_rng(202604)

    zh_font_path, _ = find_font([(r"C:\Windows\Fonts\kaiu.ttf", 0), (r"C:\Windows\Fonts\simkai.ttf", 0)])
    en_font_path, _ = find_font(
        [
            (r"C:\Windows\Fonts\segoeprb.ttf", 0),
            (r"C:\Windows\Fonts\segoepr.ttf", 0),
            (r"C:\Windows\Fonts\Inkfree.ttf", 0),
            (zh_font_path, 0),
        ]
    )

    w, h = 1654, 2339
    # Cream notebook paper
    img = Image.new("RGBA", (w, h), (250, 247, 238, 255))
    draw = ImageDraw.Draw(img)

    # Ruled horizontal notebook lines + left margin line
    draw.line([(135, 0), (135, h)], fill=(232, 188, 188, 255), width=3)
    for line_y in range(190, h - 120, 108):
        draw.line([(0, line_y), (w, line_y)], fill=(208, 220, 236, 255), width=2)

    f_title_zh = ImageFont.truetype(zh_font_path, 66)
    f_title_en = ImageFont.truetype(en_font_path, 56)
    f_body_zh = ImageFont.truetype(zh_font_path, 52)
    f_body_en = ImageFont.truetype(en_font_path, 46)

    # Slight natural handwriting line tilt across the notebook page
    _draw_handwritten_line(img, 165, 118, "主管週會交辦紀錄（手寫筆記）", f_title_zh, f_title_en, py_rng, ink_rgb=(18, 42, 96))
    _draw_handwritten_line(img, 165, 228, "編號 MEET-2026-04　記錄人 林經理", f_body_zh, f_body_en, py_rng)

    handwritten_lines = [
        "1. 第三季系統升級定於 8 月 15 日正式上線。",
        "2. 資料庫每日異地備份保留期限改為 90 天。",
        "3. 壓力測試目標需達到每秒 200 筆請求。",
        "4. 資安稽核報告須於 7 月 30 日前送交總經理。",
        "5. 負責人為研發部林經理，每週五回報進度。",
    ]
    y = 336
    for line in handwritten_lines:
        _draw_handwritten_line(img, 165, y, line, f_body_zh, f_body_en, py_rng)
        y += 108

    # Gentle ink softness + paper grain
    rgb = img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.35))
    arr = np.asarray(rgb, dtype=np.float32)
    noise = np_rng.normal(0.0, 3.5, arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    final_img = Image.fromarray(arr)

    save_image_as_pdf(final_img, out_path, jpeg_quality=88)
    return {
        "id": "handwritten",
        "type_zh": "手寫 PDF",
        "filename": out_path.name,
        "kb_id": "kb-pdf-cases",
        "acl_groups": ["engineering", "all"],
        "has_text_layer": False,
        "expected_fast_path": False,
        "query": "第三季系統升級預計幾月幾日上線？資料庫備份保留幾天？負責人是誰？",
        "key_facts": ["MEET-2026-04", "8", "15", "90", "200", "7", "30", "林經理"],
        "ground_truth_text": "\n".join(handwritten_lines),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        build_digital_pdf(OUT_DIR / "01_電子檔_企業財務報銷規範.pdf"),
        build_scanned_pdf(OUT_DIR / "02_掃描檔_採購退換貨SOP.pdf"),
        build_photo_pdf(OUT_DIR / "03_拍照檔_資訊設備領用單.pdf"),
        build_handwritten_pdf(OUT_DIR / "04_手寫檔_主管會議交辦紀錄.pdf"),
    ]
    manifest = {"cases": cases}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in cases:
        size_kb = (OUT_DIR / c["filename"]).stat().st_size / 1024
        print(f"Generated {c['type_zh']:8s} -> {c['filename']} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
