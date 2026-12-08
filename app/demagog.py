"""Предобработка текста через Demagog-RS (CPU-CLI, без GUI и OpenGL).

Архив с бинарником и словарями вшит в exe; при первом использовании он
распаковывается в LOCALAPPDATA. При ошибке текст возвращается как есть.
"""
import os
import re
import shutil
import subprocess
import tempfile
import threading
import zipfile
from pathlib import Path

from config import BUNDLE_DIR, FROZEN, ROOT

VERSION = "0.1.16"
ZIP_NAME = f"Demagog-RS-{VERSION}-win64.zip"
URL = f"https://github.com/neverbusher/Demagog-RS/releases/download/v{VERSION}/{ZIP_NAME}"
CACHE = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "TinyVanya" / "demagog-rs"
EXE = CACHE / "Demagog-RS-cpu.exe"
_MARK = CACHE / ".version"
_TAG = re.compile(r"<([^<>]*)>")
_lock = threading.Lock()
last_warning = None


def _source_zip() -> Path | None:
    # PyInstaller кладёт файл из datas в каталог с именем точки назначения
    candidates = [BUNDLE_DIR / "demagog-rs.zip" / ZIP_NAME,
                  BUNDLE_DIR / "demagog-rs.zip"]
    if not FROZEN:
        candidates.append(ROOT / "vendor" / "demagog-rs" / ZIP_NAME)
    return next((p for p in candidates if p.is_file()), None)


def _download() -> Path:
    import requests

    target = CACHE.parent / ZIP_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(URL, timeout=180)
    response.raise_for_status()
    part = target.with_suffix(".zip.part")
    part.write_bytes(response.content)
    part.replace(target)
    return target


def ensure_installed() -> Path:
    """Распаковать Demagog-RS один раз и вернуть путь к CPU-исполняемому файлу."""
    with _lock:
        if EXE.is_file() and _MARK.is_file() and _MARK.read_text(encoding="ascii").strip() == VERSION:
            return EXE
        source = _source_zip() or _download()
        if CACHE.exists():
            shutil.rmtree(CACHE)
        CACHE.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                rel = name.split("/", 1)[1] if name.startswith("Demagog-RS/") else name
                if not rel or rel.endswith("/") or ".." in rel.split("/"):
                    continue
                if rel.split("/", 1)[0] != "dic" and rel not in (
                        "Demagog-RS-cpu.exe", "LICENSE.txt", "THIRD_PARTY_NOTICES.md"):
                    continue
                dest = CACHE / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
        if not EXE.is_file():
            raise RuntimeError("в архиве Demagog-RS нет CPU-версии")
        _MARK.write_text(VERSION, encoding="ascii")
        return EXE


def preprocess(text: str) -> str:
    """Нормализация, ударения и ё-фикация через Demagog-RS; fail-open."""
    global last_warning
    last_warning = None
    if not text or not text.strip():
        return text
    try:
        exe = ensure_installed()
        with tempfile.TemporaryDirectory(prefix="tv_demagog_") as td:
            src, dst = Path(td) / "in.txt", Path(td) / "out.txt"
            src.write_text(text, encoding="utf-8")
            proc = subprocess.run(
                [str(exe), "--cli", "--input", str(src), "--output", str(dst),
                 "--remove-empty-lines", "--line-periods"],
                cwd=str(CACHE), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
            if proc.returncode != 0 or not dst.is_file():
                detail = (proc.stderr or proc.stdout).decode("utf-8", "replace").strip().splitlines()
                raise RuntimeError(detail[-1] if detail else f"код возврата {proc.returncode}")
            result = dst.read_text(encoding="utf-8", errors="replace")
        # служебные теги чисел/даты (<слово::форма>) для tiny-vanya не нужны
        result = _TAG.sub(lambda m: (m.group(1).split("::", 1)[0]
                                     if not m.group(1).startswith(":") else ""), result)
        return result if result.strip() else text
    except Exception as exc:
        last_warning = f"Demagog-RS не применён: {exc}"
        return text
