"""Парсинг .txt / .fb2 / .fb2.zip и нарезка на главы или куски по 50 КБ."""
import html
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

CHAPTER_RE = re.compile(
    r"^\s*(?:глава|chapter|часть|книга|раздел|пролог|эпилог|введение|послесловие|"
    r"§\s*\d+|[IVXLCDM]+\.)\b[^\n]{0,120}$",
    re.IGNORECASE,
)
DEFAULT_LIMIT_BYTES = 50 * 1024


def _local(tag: str) -> str:
    return tag.split("}")[-1].lower()


def _clean(s: str) -> str:
    return " ".join(html.unescape(s).split())


def _title_of(elem) -> str:
    for child in elem:
        if _local(child.tag) == "title":
            return _clean("".join(child.itertext()))
    return ""


def _paras(elem) -> list[str]:
    """Текст element: <p>, а также стихи <stanza>/<v> и вложенные <poem>/<epigraph>."""
    out = []
    for child in elem:
        name = _local(child.tag)
        if name == "title":
            continue
        if name == "p":
            t = _clean("".join(child.itertext()))
            if len(t) >= 2:
                out.append(t)
        elif name == "stanza":
            lines = [_clean("".join(v.itertext()))
                     for v in child.iter() if _local(v.tag) == "v"]
            lines = [x for x in lines if x]
            if lines:
                out.append(" ".join(lines))
        elif name == "section":
            continue  # главы обрабатывает вызывающий код
        else:
            out.extend(_paras(child))
    return out


def _chapters_from(elem, fallback: str = "") -> list[tuple[str, str]]:
    secs = [c for c in elem if _local(c.tag) == "section"]
    if len(secs) == 1:
        inner = _chapters_from(secs[0], _title_of(secs[0]) or fallback)
        direct = _paras(elem)
        if direct and inner:
            inner[0] = (inner[0][0], "\n\n".join(direct) + "\n\n" + inner[0][1])
        return inner
    if len(secs) >= 2:
        chapters = []
        for i, sec in enumerate(secs, 1):
            paras = _paras(sec)
            if paras:
                chapters.append((_title_of(sec) or fallback or f"Section {i}",
                                 "\n\n".join(paras)))
        direct = _paras(elem)
        if direct and chapters:
            chapters[0] = (chapters[0][0], "\n\n".join(direct) + "\n\n" + chapters[0][1])
        return chapters
    paras = _paras(elem)
    return [(_title_of(elem) or fallback, "\n\n".join(paras))] if paras else []


def _fb2_chapters(data: bytes) -> list[tuple[str, str]]:
    root = ET.fromstring(data)
    bodies = [e for e in root.iter() if _local(e.tag) == "body"]
    if not bodies:
        return []
    body = bodies[0]
    top = [c for c in body if _local(c.tag) == "section"]
    if len(top) >= 2:
        chapters = []
        for sec in top:
            chapters.extend(_chapters_from(sec, _title_of(sec)))
        if chapters:
            return chapters
    return _chapters_from(body)


def _txt_chapters(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    marks = [i for i, line in enumerate(lines) if CHAPTER_RE.match(line)]
    if len(marks) < 2:
        return [("", text)]
    chapters = []
    head = "\n".join(lines[:marks[0]]).strip()
    if head:
        chapters.append(("Вступление", head))
    for n, start in enumerate(marks):
        end = marks[n + 1] if n + 1 < len(marks) else len(lines)
        body = "\n".join(lines[start:end]).strip()
        if body:
            chapters.append((lines[start].strip(), body))
    return chapters


def _split_long(text: str, limit: int) -> list[str]:
    out, cur = [], ""
    for sentence in re.split(r"(?<=[.!?…])\s+", text):
        b = len((cur + " " + sentence).encode("utf-8"))
        if cur and b > limit:
            out.append(cur)
            cur = sentence
        else:
            cur = (cur + " " + sentence).strip()
    if cur:
        out.append(cur)
    # всё ещё слишком длинное — режем по символам с запасом
    final = []
    for part in out:
        while len(part.encode("utf-8")) > limit:
            cut = int(limit * 0.45)
            while cut < len(part) and len(part[:cut + 1].encode("utf-8")) <= limit:
                cut += 1
            final.append(part[:cut])
            part = part[cut:].lstrip()
        if part:
            final.append(part)
    return final


def split_by_size(text: str, limit_bytes: int = DEFAULT_LIMIT_BYTES) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur, size = [], [], 0
    for p in paras:
        b = len(p.encode("utf-8")) + 2
        if len(p.encode("utf-8")) > limit_bytes:
            if cur:
                chunks.append("\n\n".join(cur))
                cur, size = [], 0
            chunks.extend(_split_long(p, limit_bytes))
            continue
        if cur and size + b > limit_bytes:
            chunks.append("\n\n".join(cur))
            cur, size = [], 0
        cur.append(p)
        size += b
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def parse_book(path: Path, *, preprocess: bool = False) -> list[dict]:
    """Возвращает список глав: {title, text}."""
    suffix = path.suffix.lower()
    if suffix in (".fb2", ".zip"):
        if suffix == ".zip":
            with zipfile.ZipFile(path) as z:
                names = [n for n in z.namelist() if n.lower().endswith(".fb2")]
                if not names:
                    raise ValueError(f"нет .fb2 внутри {path.name}")
                data = z.read(names[0])
        else:
            data = path.read_bytes()
        chapters = _fb2_chapters(data)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        if preprocess:
            from demagog import preprocess as demagog_preprocess
            text = demagog_preprocess(text)
        chapters = _txt_chapters(text)

    # очень короткие «главы» (титулы, оглавление) приклеиваем к следующей
    merged = []
    pending_title, pending_text = "", ""
    for title, text in chapters:
        pending_text = (pending_text + "\n\n" + text).strip() if pending_text else text.strip()
        pending_title = pending_title or title
        if len(pending_text) < 200:
            continue
        merged.append((pending_title, pending_text))
        pending_title, pending_text = "", ""
    if pending_text:
        merged.append((pending_title or (chapters[-1][0] if chapters else ""), pending_text))
    chapters = merged
    if preprocess and suffix != ".txt":
        from demagog import preprocess as demagog_preprocess
        chapters = [(title, demagog_preprocess(text)) for title, text in merged]

    result = []
    for title, text in chapters:
        if len(text.encode("utf-8")) <= DEFAULT_LIMIT_BYTES:
            result.append({"title": title, "text": text})
        else:
            for part in split_by_size(text):
                result.append({"title": title, "text": part})
    if not result:
        raise ValueError(f"пустая книга: {path.name}")
    return result


def discover(input_dir: Path) -> list[Path]:
    files = []
    for p in sorted(input_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".txt", ".fb2", ".zip"):
            files.append(p)
    return files
