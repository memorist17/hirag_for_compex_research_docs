#!/usr/bin/env python3
"""
PDFをHiRAG用のプレーンテキスト／JSONLデータセットに変換するユーティリティ。
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import fitz  # PyMuPDF
from tqdm import tqdm


@dataclass(frozen=True)
class PageRecord:
    page: int
    text: str

    def to_json(self) -> str:
        payload = {
            "doc_id": f"page-{self.page:04d}",
            "page": self.page,
            "content": self.text,
        }
        return json.dumps(payload, ensure_ascii=False)


def clean_text(text: str) -> str:
    return "\n".join(
        line.rstrip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    ).strip()


def extract_pages(pdf_path: Path) -> list[PageRecord]:
    document = fitz.open(pdf_path.as_posix())
    records: list[PageRecord] = []
    for page in tqdm(document, desc="PDFページ抽出", unit="page"):
        text = clean_text(page.get_text("text"))
        if text:
            records.append(PageRecord(page=page.number + 1, text=text))
    document.close()
    return records


def write_outputs(records: Sequence[PageRecord], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "raw_documents.jsonl"
    txt_path = output_dir / "document.txt"
    meta_path = output_dir / "metadata.json"

    total_chars = 0
    with jsonl_path.open("w", encoding="utf-8") as jsonl_file, txt_path.open(
        "w", encoding="utf-8"
    ) as txt_file:
        for record in records:
            jsonl_file.write(record.to_json() + "\n")
            txt_file.write(f"# Page {record.page}\n{record.text}\n\n")
            total_chars += len(record.text)

    metadata = {
        "pages": len(records),
        "characters": total_chars,
        "jsonl": jsonl_path.as_posix(),
        "text": txt_path.as_posix(),
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert PDF into HiRAG friendly dataset")
    parser.add_argument("pdf", type=Path, help="入力PDFパス")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="出力ディレクトリ (例: datasets/document)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pdf_path = args.pdf.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDFが見つかりません: {pdf_path}")

    records = extract_pages(pdf_path)
    if not records:
        raise RuntimeError("ページからテキストを抽出できませんでした。")
    write_outputs(records, output_dir)


if __name__ == "__main__":
    main()

