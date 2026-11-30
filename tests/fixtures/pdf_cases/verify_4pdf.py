#!/usr/bin/env python3
"""End-to-end verification of all 4 PDF test cases against a running yuuzu-rag server:

  1. 電子檔 PDF (Digital PDF)
  2. 掃描 PDF   (Scanned PDF)
  3. 拍照 PDF   (Phone-Photo PDF)
  4. 手寫 PDF   (Handwritten PDF)

Measures upload+parse/OCR latency, chunk/page/bbox extraction, key-fact recall,
character-level recall (CER-style), Top-1 retrieval precision across the 4 PDFs,
and grounded chat citation output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(ROOT / ".agents" / "skills" / "verify" / "scripts"))
import verify as v  # noqa: E402


def http_json(method: str, url: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except Exception:
            return err.code, {"raw": raw}


def normalize_for_eval(text: str) -> str:
    # Strip whitespace and common fullwidth/halfwidth punctuation variance for fair CJK OCR recall
    text = re.sub(r"\s+", "", text)
    return text.replace("，", ",").replace("。", ".").replace("：", ":").replace("（", "(").replace("）", ")")


def char_recall_metrics(ground_truth: str, extracted: str) -> dict:
    gt_chars = [ch for ch in normalize_for_eval(ground_truth) if ch.isalnum() or "\u4e00" <= ch <= "\u9fff"]
    ext_norm = normalize_for_eval(extracted)
    if not gt_chars:
        return {"gt_chars": 0, "matched_chars": 0, "char_recall_pct": 100.0}
    # Multiset intersection so duplicate characters aren't over-counted
    from collections import Counter

    gt_cnt = Counter(gt_chars)
    ext_cnt = Counter(ext_norm)
    matched = sum(min(count, ext_cnt[ch]) for ch, count in gt_cnt.items())
    total = len(gt_chars)
    return {
        "gt_chars": total,
        "matched_chars": matched,
        "char_recall_pct": round(100.0 * matched / total, 1),
    }


def fact_recall_metrics(key_facts: list[str], extracted: str) -> dict:
    ext_norm = normalize_for_eval(extracted)
    matched = []
    missing = []
    for fact in key_facts:
        f_norm = normalize_for_eval(fact)
        if f_norm in ext_norm or fact in extracted:
            matched.append(fact)
        else:
            missing.append(fact)
    return {
        "matched": len(matched),
        "total": len(key_facts),
        "recall_pct": round(100.0 * len(matched) / max(1, len(key_facts)), 1),
        "missing": missing,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default=str(ROOT / ".audit" / "test-4pdf-results.json"))
    args = ap.parse_args()

    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]

    st_h, health = http_json("GET", f"{args.base}/api/v1/health", timeout=10.0)
    assert st_h == 200, f"health check failed: {st_h} {health}"

    report: dict = {
        "base": args.base,
        "health": health,
        "cases": [],
        "all_uploaded": True,
        "all_top1_matched": True,
        "all_cited": True,
    }

    # Phase 1: Upload all 4 PDFs into kb-pdf-cases
    uploaded_meta: list[dict] = []
    for case in cases:
        pdf_path = HERE / case["filename"]
        pdf_bytes = pdf_path.read_bytes()
        mp_body, mp_ctype = v.multipart(
            {
                "acl_groups": json.dumps(case["acl_groups"]),
                "template_type": case["id"],
                "effective_date": "2026-01-01",
                "replace_existing": "true",
            },
            ("file", case["filename"], pdf_bytes),
        )
        req = urllib.request.Request(
            f"{args.base}/api/v1/kbs/{case['kb_id']}/documents",
            data=mp_body,
            headers={"Content-Type": mp_ctype},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=240.0) as resp:
                up = json.loads(resp.read().decode("utf-8"))
                st = resp.status
        except urllib.error.HTTPError as err:
            st = err.code
            up = {"error": err.read().decode("utf-8", errors="replace")}
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)

        entry: dict = {
            "id": case["id"],
            "type_zh": case["type_zh"],
            "filename": case["filename"],
            "pdf_kb": round(len(pdf_bytes) / 1024, 1),
            "upload_status": st,
            "upload_ms": dt_ms,
        }
        if st != 200:
            entry["error"] = up
            report["all_uploaded"] = False
            report["all_top1_matched"] = False
            report["all_cited"] = False
            uploaded_meta.append(entry)
            continue

        entry["doc_id"] = up["doc_id"]
        entry["chunk_count"] = up["chunk_count"]

        st_c, ch_body = http_json(
            "GET",
            f"{args.base}/api/v1/kbs/{case['kb_id']}/chunks?doc_id={up['doc_id']}&limit=50",
            timeout=30.0,
        )
        items = ch_body.get("items", []) if st_c == 200 else []
        extracted = "\n".join(it["content"] for it in items)
        pages = sorted({it["metadata"]["page_no"] for it in items if it["metadata"].get("page_no") is not None})
        bboxes = sum(len(it["metadata"].get("bboxes") or []) for it in items)

        entry["pages"] = pages
        entry["total_bboxes"] = bboxes
        entry["extracted_text"] = extracted
        entry["fact_recall"] = fact_recall_metrics(case["key_facts"], extracted)
        entry["char_recall"] = char_recall_metrics(case["ground_truth_text"], extracted)
        uploaded_meta.append(entry)

    # Phase 2: Retrieve & Chat across ALL 4 ingested PDFs in the same KB (tests true cross-doc discrimination!)
    for case, entry in zip(cases, uploaded_meta):
        if entry["upload_status"] != 200:
            report["cases"].append(entry)
            continue

        t0 = time.perf_counter()
        st_r, ret = http_json(
            "POST",
            f"{args.base}/api/v1/retrieval/test",
            {
                "query": case["query"],
                "user_groups": ["finance", "engineering", "all"],
                "kb_ids": [case["kb_id"]],
                "top_k": 5,
                "candidate_k": 20,
                "score_threshold": 0.05,
            },
            timeout=120.0,
        )
        ret_ms = round((time.perf_counter() - t0) * 1000, 1)
        chunks = ret.get("chunks", []) if st_r == 200 else []
        top1 = chunks[0] if chunks else None
        top1_file = top1["metadata"]["filename"] if top1 else None
        top1_ok = top1_file == case["filename"]
        if not top1_ok:
            report["all_top1_matched"] = False
        entry["retrieval"] = {
            "status": st_r,
            "latency_ms": ret_ms,
            "total_hits": ret.get("total_hits", 0),
            "top1_filename": top1_file,
            "top1_score": round(top1["score"], 4) if top1 else None,
            "top1_matched": top1_ok,
        }

        t0 = time.perf_counter()
        st_ch, chat = http_json(
            "POST",
            f"{args.base}/api/v1/chat",
            {
                "query": case["query"],
                "user_groups": ["finance", "engineering", "all"],
                "kb_ids": [case["kb_id"]],
                "top_k": 3,
                "score_threshold": 0.05,
            },
            timeout=120.0,
        )
        chat_ms = round((time.perf_counter() - t0) * 1000, 1)
        cites = chat.get("citations", []) if st_ch == 200 else []
        cited_ok = (
            st_ch == 200
            and bool(chat.get("llm_called"))
            and len(cites) >= 1
            and any(c["filename"] == case["filename"] and c["page_no"] is not None and len(c["bboxes"]) > 0 for c in cites)
        )
        if not cited_ok:
            report["all_cited"] = False
        entry["chat"] = {
            "status": st_ch,
            "latency_ms": chat_ms,
            "llm_called": chat.get("llm_called"),
            "citations_count": len(cites),
            "cited_matching_doc_with_bbox": cited_ok,
            "answer_preview": (chat.get("answer") or "")[:200],
        }
        report["cases"].append(entry)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Concise summary table
    for c in report["cases"]:
        fr = c.get("fact_recall", {})
        cr = c.get("char_recall", {})
        rt = c.get("retrieval", {})
        ch = c.get("chat", {})
        print(
            f"[{c['type_zh']:8s}] status={c['upload_status']} upload={c['upload_ms']:7.1f}ms "
            f"chunks={c.get('chunk_count', 0)} bboxes={c.get('total_bboxes', 0)} "
            f"fact={fr.get('recall_pct', 0):5.1f}% char={cr.get('char_recall_pct', 0):5.1f}% "
            f"top1={rt.get('top1_matched')}({rt.get('top1_score')}) cite={ch.get('cited_matching_doc_with_bbox')}"
        )
    if not (report["all_uploaded"] and report["all_top1_matched"] and report["all_cited"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
