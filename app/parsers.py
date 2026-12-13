"""Extract plain text from uploaded files."""
import csv
import io
import json
from pathlib import Path


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(f"[page {i+1}]\n{p.extract_text() or ''}" for i, p in enumerate(reader.pages))
    if ext == ".docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)
    if ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        out = []
        for ws in wb.worksheets:
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue
            header = [str(h) if h is not None else f"col{i}" for i, h in enumerate(rows[0])]
            out.append(f"[sheet {ws.title}]")
            for r in rows[1:]:
                out.append("; ".join(f"{h}: {v}" for h, v in zip(header, r) if v is not None))
        return "\n".join(out)
    text = data.decode("utf-8", errors="ignore")
    if ext in (".csv", ".tsv"):
        reader = csv.reader(io.StringIO(text), delimiter="\t" if ext == ".tsv" else ",")
        rows = list(reader)
        if not rows:
            return ""
        header = rows[0]
        return "\n".join("; ".join(f"{h}: {v}" for h, v in zip(header, r) if v) for r in rows[1:])
    if ext == ".json":
        try:
            return json.dumps(json.loads(text), indent=1, ensure_ascii=False)
        except Exception:
            return text
    return text  # txt, md, html, log, etc.


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunking with overlap (sizes in characters)."""
    paras = [p.strip() for p in text.replace("\r", "").split("\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:  # split very long paragraphs
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p[:size])
            p = p[size - overlap:]
        if len(cur) + len(p) + 1 > size and cur:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n" + p
        else:
            cur = (cur + "\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    return chunks
