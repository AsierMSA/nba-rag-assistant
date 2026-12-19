"""Extraccion de texto PDF y chunking estructural de documentos."""

from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

from .config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from .models import ChunkUnit

MAX_DOCX_XML_BYTES = 8 * 1024 * 1024


@lru_cache(maxsize=8)
def pdf_to_pages_cached(pdf_path_str: str) -> tuple[str, ...]:
    return tuple(pdf_to_pages(Path(pdf_path_str)))


def is_user_source(source_file: str) -> bool:
    lowered = source_file.lower()
    return lowered.startswith("user/") or lowered.startswith("uploads/")


def pdf_to_pages(pdf_path: Path) -> list[str]:
    import os
    pages: list[str] = []
    pdftotext_path = os.getenv("PDFTOTEXT_BIN") or "pdftotext"
    resolved_bin = shutil.which(pdftotext_path) or (pdftotext_path if os.path.exists(pdftotext_path) else None)
    if resolved_bin:
        try:
            command = [resolved_bin, "-layout", "-enc", "UTF-8", str(pdf_path), "-"]
            result = subprocess.run(command, capture_output=True, encoding="utf-8", check=True)
            raw_text = result.stdout or ""
            pages = [normalize_text(page) for page in raw_text.split("\f") if normalize_text(page)]
        except Exception:
            pages = []
    if not pages:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            if not resolved_bin:
                raise RuntimeError(
                    "Para leer PDF instala Poppler (pdftotext) o la dependencia pypdf."
                ) from exc
            return []
        pages = [
            normalized
            for page in PdfReader(str(pdf_path)).pages
            if (normalized := normalize_text(page.extract_text() or ""))
        ]
    return pages


def text_file_to_pages(path: Path) -> list[str]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    pages = [normalize_text(part) for part in text.split("\f")]
    return [page for page in pages if page]


def docx_to_pages(path: Path) -> list[str]:
    """Extrae texto DOCX sin depender de Microsoft Word ni python-docx."""
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_DOCX_XML_BYTES:
                raise RuntimeError("El contenido XML del DOCX es demasiado grande.")
            xml = archive.read(info)
            if len(xml) > MAX_DOCX_XML_BYTES:
                raise RuntimeError("El contenido XML del DOCX es demasiado grande.")
    except (KeyError, zipfile.BadZipFile) as exc:
        raise RuntimeError("El archivo DOCX no es valido o esta corrupto.") from exc

    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise RuntimeError("No se pudo interpretar el contenido del DOCX.") from exc

    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    body = root.find(f"{namespace}body")
    container = body if body is not None else root
    blocks: list[str] = []

    for child in container:
        if child.tag == f"{namespace}p":
            text = "".join(node.text or "" for node in child.iter(f"{namespace}t")).strip()
            if text:
                blocks.append(text)
        elif child.tag == f"{namespace}tbl":
            for row in child.findall(f"{namespace}tr"):
                cells: list[str] = []
                for cell in row.findall(f"{namespace}tc"):
                    cell_parts = [
                        "".join(node.text or "" for node in p.iter(f"{namespace}t")).strip()
                        for p in cell.findall(f"{namespace}p")
                    ]
                    cell_text = " ".join(part for part in cell_parts if part)
                    if cell_text:
                        cells.append(cell_text)
                if cells:
                    blocks.append(" | ".join(cells))

    if not blocks:
        for paragraph in root.iter(f"{namespace}p"):
            text = "".join(node.text or "" for node in paragraph.iter(f"{namespace}t")).strip()
            if text:
                blocks.append(text)

    normalized = normalize_text("\n\n".join(blocks))
    return [normalized] if normalized else []


def document_to_pages(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return pdf_to_pages(path)
    if suffix in {".txt", ".md", ".markdown"}:
        return text_file_to_pages(path)
    if suffix == ".docx":
        return docx_to_pages(path)
    raise RuntimeError("Formato no soportado. Usa PDF, TXT, Markdown o DOCX.")


def normalize_text(text: str) -> str:
    lines = []
    previous_blank = False
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line.strip())
        if is_page_artifact_line(line):
            continue
        if not line:
            if lines and not previous_blank:
                lines.append("")
            previous_blank = True
            continue
        lines.append(line)
        previous_blank = False
    cleaned = "\n".join(lines)
    return cleaned.strip()


def is_page_artifact_line(line: str) -> bool:
    if not line:
        return False
    if re.fullmatch(r"-\s*\d+\s*-", line):
        return True
    if re.fullmatch(r"\d+\s+Article\s+[IVXLCDM]+", line, flags=re.IGNORECASE):
        return True
    if re.fullmatch(r"Article\s+[IVXLCDM]+\s+\d+", line, flags=re.IGNORECASE):
        return True
    return False


def chunk_pages(
    source_file: str,
    pages: list[str],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[tuple[int, int, int, str]]:
    chunks: list[tuple[int, int, int, str]] = []
    units = structured_chunk_units(source_file, pages)
    chunk_index = 0
    current_context: tuple[str, ...] | None = None
    current_body = ""
    current_start_page = 1
    current_end_page = 1

    def append_chunk(
        page_start: int,
        page_end: int,
        context: tuple[str, ...],
        body: str,
    ) -> None:
        nonlocal chunk_index
        text = render_chunk_text(source_file, context, page_start, page_end, body)
        if text.strip():
            chunks.append((chunk_index, page_start, page_end, text))
            chunk_index += 1

    def flush_current() -> None:
        nonlocal current_body, current_context
        if current_body.strip() and current_context is not None:
            append_chunk(
                current_start_page,
                current_end_page,
                current_context,
                current_body,
            )
        current_body = ""
        current_context = None

    for unit in units:
        unit_text = unit.content.strip()
        if not unit_text:
            continue

        unit_rendered = render_chunk_text(
            source_file,
            unit.context,
            unit.page_start,
            unit.page_end,
            unit_text,
        )
        if len(unit_rendered) > chunk_size:
            flush_current()
            header_size = len(
                render_chunk_text(
                    source_file,
                    unit.context,
                    unit.page_start,
                    unit.page_end,
                    "",
                )
            )
            body_limit = max(400, chunk_size - header_size)
            for part in split_long_text(unit_text, body_limit, overlap):
                append_chunk(unit.page_start, unit.page_end, unit.context, part)
            continue

        if current_context != unit.context:
            flush_current()
            current_context = unit.context
            current_body = unit_text
            current_start_page = unit.page_start
            current_end_page = unit.page_end
            continue

        candidate_body = f"{current_body}\n\n{unit_text}".strip()
        candidate = render_chunk_text(
            source_file,
            unit.context,
            current_start_page,
            unit.page_end,
            candidate_body,
        )
        if len(candidate) <= chunk_size:
            current_body = candidate_body
            current_end_page = unit.page_end
        else:
            flush_current()
            current_context = unit.context
            current_body = unit_text
            current_start_page = unit.page_start
            current_end_page = unit.page_end

    flush_current()
    return chunks


def structured_chunk_units(source_file: str, pages: list[str]) -> list[ChunkUnit]:
    units: list[ChunkUnit] = []
    active_major = ""
    active_section = ""
    active_subsection = ""

    for page_number, page_text in enumerate(pages, start=1):
        paragraph_lines: list[str] = []

        def current_context() -> tuple[str, ...]:
            return tuple(
                item for item in (active_major, active_section, active_subsection) if item
            )

        def flush_paragraph() -> None:
            if not paragraph_lines:
                return
            content = "\n".join(paragraph_lines).strip()
            paragraph_lines.clear()
            if content and not is_redundant_heading_unit(
                source_file,
                content,
                current_context(),
            ):
                units.append(
                    ChunkUnit(
                        page_start=page_number,
                        page_end=page_number,
                        context=current_context(),
                        content=content,
                    )
                )

        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line:
                flush_paragraph()
                continue

            heading_kind = classify_structural_heading(source_file, line)
            if heading_kind:
                flush_paragraph()
                if heading_kind == "major":
                    active_major = line
                    active_section = ""
                    active_subsection = ""
                elif heading_kind == "section":
                    active_section = line
                    active_subsection = ""
                elif heading_kind == "subsection":
                    active_subsection = line
                paragraph_lines.append(line)
                continue

            if paragraph_lines and starts_new_paragraph(line):
                flush_paragraph()
            paragraph_lines.append(line)

        flush_paragraph()

    return units


def classify_structural_heading(source_file: str, line: str) -> str | None:
    source = source_file.lower()
    user_doc = is_user_source(source_file)
    markdown_heading = re.match(r"^(#{1,6})\s+\S", line)
    if markdown_heading:
        level = len(markdown_heading.group(1))
        if level <= 2:
            return "major"
        if level <= 4:
            return "section"
        return "subsection"
    if not user_doc:
        if re.match(r"^RULE NO\.\s*\d+[A-Z]?[—-]", line, flags=re.IGNORECASE):
            return "major"
        if re.match(r"^Section\s+[IVXLCDM]+[—-]", line, flags=re.IGNORECASE):
            return "section"
        if "cba" in source:
            if re.fullmatch(r"ARTICLE\s+[IVXLCDM]+", line, flags=re.IGNORECASE):
                return "major"
            if re.match(r"^Section\s+\d+[A-Za-z0-9().-]*\.\s+\S", line):
                return "section"
        if "rules" in source or "playing" in source:
            if re.match(r"^[A-Z]\.\s+\S", line) and len(line) <= 80:
                return "subsection"
    if re.fullmatch(r"[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ0-9 ,.'()/&-]{8,}", line) and len(line) <= 90:
        return "section" if (not user_doc and "cba" in source) else "major"
    return None


def is_redundant_heading_unit(
    source_file: str,
    content: str,
    context: tuple[str, ...],
) -> bool:
    normalized = content.strip().lower()
    if not normalized or len(content) > 140 or "\n" in content:
        return False
    if normalized in {item.lower() for item in context}:
        return True
    document_title = document_title_for_source(source_file).lower()
    return normalized in {
        document_title,
        "official rules",
        "definitions",
    }


def starts_new_paragraph(line: str) -> bool:
    return bool(
        re.match(r"^\([a-z]{1,2}\)\s+\S", line)
        or re.match(r"^\([0-9]+\)\s+\S", line)
        or re.match(r"^[a-z]\.\s+\S", line)
        or re.match(r"^[ivxlcdm]+\.\s+\S", line, flags=re.IGNORECASE)
        or line.startswith("EXCEPTION:")
        or line.startswith("EXCEPTIONS:")
    )


def render_chunk_text(
    source_file: str,
    context: tuple[str, ...],
    page_start: int,
    page_end: int,
    body: str,
) -> str:
    page_label = f"{page_start}" if page_start == page_end else f"{page_start}-{page_end}"
    header = [
        f"Document: {document_title_for_source(source_file)}",
        *(f"Section: {item}" for item in context),
        f"Pages: {page_label}",
    ]
    content = body.strip()
    if content:
        return "\n".join(header) + "\n\n" + content
    return "\n".join(header)


def document_title_for_source(source_file: str) -> str:
    lowered = source_file.lower()
    if not is_user_source(source_file):
        if "cba" in lowered:
            return "NBA Collective Bargaining Agreement"
        if "rules" in lowered or "playing" in lowered:
            return "Official NBA Playing Rules"
    return Path(source_file).stem.replace("_", " ").replace("-", " ")


def natural_chunk_end(text: str, start: int, limit: int) -> int:
    end = min(start + limit, len(text))
    if end >= len(text):
        return len(text)
    min_end = min(len(text), start + max(180, int(limit * 0.55)))
    best = -1
    best_len = 0
    for pattern in ("\n\n", "\n", ". ", "; ", ": ", ") "):
        position = text.rfind(pattern, min_end, end)
        if position > best:
            best = position
            best_len = len(pattern)
    if best != -1:
        return best + best_len
    space = text.rfind(" ", min_end, end)
    if space != -1:
        return space + 1
    return end


def natural_overlap_start(text: str, preferred_start: int, end: int) -> int:
    if preferred_start <= 0:
        return 0
    search_end = min(end, preferred_start + 180)
    for pattern in ("\n\n", "\n", ". ", "; ", ": ", " "):
        position = text.find(pattern, preferred_start, search_end)
        if position != -1:
            return position + len(pattern)
    return preferred_start


def split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = natural_chunk_end(text, start, chunk_size)
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        preferred_start = max(0, end - overlap)
        next_start = natural_overlap_start(text, preferred_start, end)
        if next_start <= start:
            next_start = end
        start = next_start
    return [chunk for chunk in chunks if chunk]
