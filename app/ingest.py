"""Files -> chunks with location metadata -> embeddings saved to disk.

Run on its own to rebuild the index from data/docs:
    python -m app.ingest
"""

import json
import re
from pathlib import Path

import docx
import numpy as np
import pymupdf
from docx.table import Table

from app import models
from app.config import settings
from app.schemas import Chunk

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}
SECTION_RE = re.compile(r"^\d+(\.\d+)*\.?\s+\S")  # "3. Scope", "4.1 In Scope"


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of `size` words that share `overlap` words."""
    words = text.split()
    if not words:
        return []
    step = max(size - overlap, 1)
    parts = []
    for start in range(0, len(words), step):
        parts.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return parts


def _is_heading(text: str, style_name: str = "") -> bool:
    style = style_name.lower()
    return style.startswith(("heading", "title")) or (len(text) < 80 and bool(SECTION_RE.match(text)))


def _units_pdf(path: Path) -> list[tuple[str, str]]:
    with pymupdf.open(path) as pdf:
        return [(f"p. {i + 1}", page.get_text()) for i, page in enumerate(pdf)]


def _units_docx(path: Path) -> list[tuple[str, str]]:
    """DOCX has no pages, so we cite the nearest heading. Tables are kept as rows."""
    document = docx.Document(str(path))
    units, title, buf = [], "Start", []
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                cells: list[str] = []
                for cell in row.cells:  # merged cells repeat, so skip duplicates
                    t = cell.text.strip()
                    if t and (not cells or cells[-1] != t):
                        cells.append(t)
                if cells:
                    buf.append(" | ".join(cells))
            continue
        text = block.text.strip()
        if not text:
            continue
        style = block.style.name if block.style is not None else ""
        if _is_heading(text, style) and buf:
            units.append((title, "\n".join(buf)))
            buf = []
        if _is_heading(text, style):
            title = text
        buf.append(text)
    if buf:
        units.append((title, "\n".join(buf)))
    return units


def _units_txt(path: Path) -> list[tuple[str, str]]:
    units, title, buf = [], "Start", []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text:
            continue
        if _is_heading(text) and buf:
            units.append((title, "\n".join(buf)))
            buf = []
        if _is_heading(text):
            title = text
        buf.append(text)
    if buf:
        units.append((title, "\n".join(buf)))
    return units


def load_file(path: Path) -> list[Chunk]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type: {suffix}")
    if suffix == ".pdf":
        units = _units_pdf(path)
    elif suffix == ".docx":
        units = _units_docx(path)
    else:
        units = _units_txt(path)

    chunks = []
    for location, text in units:
        for part in split_words(text, settings.chunk_words, settings.chunk_overlap):
            chunk_id = f"{path.stem}::{len(chunks):04d}"
            chunks.append(Chunk(chunk_id=chunk_id, doc=path.name, location=location, text=part))
    return chunks


def chunk_text_for_search(chunk: Chunk) -> str:
    """Text used by both retrievers: file name and location help exact-term queries."""
    return f"{chunk.doc} | {chunk.location}\n{chunk.text}"


def build_index(docs_dir: Path | None = None, index_dir: Path | None = None) -> dict:
    docs_dir = docs_dir or settings.docs_dir
    index_dir = index_dir or settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[Chunk] = []
    skipped: dict[str, str] = {}
    for path in sorted(docs_dir.glob("*")):
        if path.suffix.lower() not in SUPPORTED:
            continue
        try:
            chunks.extend(load_file(path))
        except Exception as exc:  # a corrupted file should not stop the rest
            skipped[path.name] = f"{type(exc).__name__}: {exc}"

    if chunks:
        embeddings = models.embed_passages([chunk_text_for_search(c) for c in chunks])
    else:
        embeddings = np.zeros((0, 1), dtype=np.float32)

    (index_dir / "chunks.jsonl").write_text("\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")
    np.save(index_dir / "embeddings.npy", embeddings)
    meta = {"embed_model": models.embed_model_name(), "dim": int(embeddings.shape[1]), "chunks": len(chunks)}
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return {"files": len({c.doc for c in chunks}), "chunks": len(chunks), "skipped": skipped, **models.describe()}


if __name__ == "__main__":
    print(build_index())
