"""Автозагрузка моделей tiny-vanya и FFmpeg при первом запуске."""
import hashlib
import os
import shutil
import threading
import zipfile
from pathlib import Path

import requests

from config import FFMPEG, FFMPEG_DIR, FROZEN, ONNX_DIR, ROOT, RUNTIME_DIR

REV = "v0.4.12"
BASE = f"https://huggingface.co/region23/tiny-vanya/resolve/{REV}"
FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"

# SHA256 из SHA256SUMS релиза — проверяем скачанные файлы.
MODEL_FILES = {
    "m1.onnx": ("91c131aef9ea12692d0159130102e3f4be7903c83f5d8403faf20fee924af1f7", 149805497),
    "m1.json": ("207c6fda01ca01edd05cda434178994d8c9d5801816ad0feb36832089979da56", 4555279),
    "f1.onnx": ("a18f51254af1ee68d73e4294764b6d4f819de4d5079a2d3beb517fd85be01dc6", 149805497),
    "f1.json": ("8c9d12916a86f21d6bc6b80b374946bf3542b1cd02f583adff68df86dfd25e22", 4555279),
}

STATE = {"status": "idle", "variant": None, "message": "", "progress": 0, "error": ""}
_lock = threading.Lock()


def status():
    with _lock:
        return dict(STATE)


def _set(**kw):
    with _lock:
        STATE.update(kw)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, target: Path, expected_sha: str | None = None):
    tmp = target.with_suffix(target.suffix + ".part")
    done = 0
    total = 0
    r = requests.get(url, stream=True, timeout=120)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1024 * 1024):
            if chunk:
                f.write(chunk)
                done += len(chunk)
                if total:
                    _set(progress=min(99, int(100 * done / total)))
    if expected_sha and _sha256(tmp) != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"не совпал SHA256 у {target.name} — файл удалён, попробуйте ещё раз")
    tmp.replace(target)


def _extract_ffmpeg(zip_path: Path):
    FFMPEG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RUNTIME_DIR / "_ffmpeg_unpack"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        found = next(tmp.rglob("ffmpeg.exe"), None)
        if found is None:
            raise RuntimeError("ffmpeg.exe не найден в архиве")
        shutil.copy2(found, FFMPEG)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _need_models() -> list[str]:
    need = []
    for name, (sha, size) in MODEL_FILES.items():
        p = ONNX_DIR / name
        if not p.is_file() or p.stat().st_size != size:
            need.append(name)
    return need


def ensure_runtime():
    if os.environ.get("TINYVANYA_FFMPEG"):
        _set(status="ready", variant="external", message="внешний FFmpeg", progress=100)
        return
    need = _need_models()
    need_ffmpeg = not FFMPEG.is_file()
    if not need and not need_ffmpeg:
        _set(status="ready", variant="existing", message="модели и FFmpeg готовы", progress=100)
        return

    total = len(need) + (1 if need_ffmpeg else 0)
    if not total:
        _set(status="ready", progress=100, message="runtime готов")
        return

    steps = 0
    _set(status="downloading", variant="cpu", progress=0, error="",
         message=f"загрузка runtime (0/{total})…")
    dl = RUNTIME_DIR / "_downloads"
    dl.mkdir(parents=True, exist_ok=True)
    try:
        for name in need:
            sha, _ = MODEL_FILES[name]
            steps += 1
            _set(message=f"загрузка {name} ({steps}/{total})", progress=int(100 * (steps - 1) / total))
            target = ONNX_DIR / name
            _download(f"{BASE}/onnx/{name}", target, sha)
            _set(progress=int(100 * steps / total))

        if need_ffmpeg:
            steps += 1
            _set(message=f"загрузка FFmpeg ({steps}/{total})", progress=int(100 * (steps - 1) / total))
            zip_path = dl / "ffmpeg-release-essentials.zip"
            if not zip_path.is_file() or zip_path.stat().st_size == 0:
                _download(FFMPEG_URL, zip_path)
            _set(message=f"распаковка FFmpeg ({steps}/{total})")
            _extract_ffmpeg(zip_path)
            _set(progress=int(100 * steps / total))

        _set(status="ready", progress=100, message="runtime готов")
    except Exception as e:
        _set(status="error", error=str(e), message=f"ошибка загрузки runtime: {e}")


LOCAL_README_HTML = """<!-- tinyvanya-readme-v1 -->
<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>Tiny Vanya Audiobook Studio — инструкция / guide</title>
<style>
body{font:15px/1.6 -apple-system,"Segoe UI",sans-serif;max-width:900px;margin:40px auto;padding:0 20px;color:#20262e}
h1{font-size:28px}h2{font-size:19px;margin-top:28px;border-bottom:1px solid #e3e7eb;padding-bottom:6px}
code{background:#f2f4f7;padding:2px 6px;border-radius:4px}a{color:#1268c3}
.box{background:#f6f8fa;border:1px solid #d9dee4;border-radius:8px;padding:14px}
.langbar{display:flex;gap:8px;margin-bottom:18px}
.langbar button{padding:6px 14px;border:1px solid #cfd6dd;background:#fff;border-radius:6px;cursor:pointer}
.langbar button.active{background:#20262e;color:#fff;border-color:#20262e}
</style></head><body>
<div class="langbar"><button id="ru" class="active" onclick="setLang('ru')">RU</button><button id="en" onclick="setLang('en')">EN</button></div>

<div class="lang-block" data-lang="ru" lang="ru">
<h1>Tiny Vanya Audiobook Studio</h1>
<p>Локальная озвучка аудиокниг моделью <b>region23/tiny-vanya</b> на CPU через ONNX Runtime. Текст не уходит в облако.</p>
<h2>1. Что сделано автоматически</h2>
<p>При первом запуске приложение само скачает ONNX-модели (по 150 МБ на голос) и FFmpeg в папки <code>models\\onnx\\</code> и <code>runtime\\ffmpeg\\</code>. Прогресс виден в правом верхнем углу интерфейса.</p>
<h2>2. Книги и результат</h2>
<p>Положите <code>.txt</code>, <code>.fb2</code> или <code>.fb2.zip</code> в <code>books_in\\</code>. Готовые MP3 появятся в <code>books_out\\</code> — по одному файлу на главу, в подпапке на книгу.</p>
<h2>3. Голос</h2>
<p>Два фиксированных голоса: <code>M1</code> (мужской) и <code>F1</code> (женский). Клонирования нет. Переключатель CPU/GPU: в GPU-режиме включён фикс <code>cudnn_conv1d_pad_to_nc1d=1</code>, без которого CUDA медленнее CPU; при отсутствии CUDA/cuDNN приложение само вернётся на CPU. Скорость 1.2 и сдвиг тона −3 полутона заданы по умолчанию.</p>
<div class="box"><strong>Как исправить чтение:</strong> ударение — <code>+</code> перед гласным (<code>з+амок</code> / <code>зам+ок</code>), вопрос — <code>^</code> перед нужным словом (<code>Ты купил ^хлеб?</code>). Цифры, даты и английские слова модель читает сама.</div>
<h2>4. Запуск</h2>
<p>Откройте <a href="http://127.0.0.1:8765">http://127.0.0.1:8765</a>. Во вкладке настроек можно поменять папки, голос, параметры речи и битрейт MP3. Настройки сохраняются в браузере.</p>
<p><a href="https://github.com/region23/tiny-vanya">Модель на Hugging Face</a> · веса — OpenRAIL, код — Apache-2.0. Не используйте голоса для выдачи себя за реальных людей.</p>
</div>

<div class="lang-block" data-lang="en" lang="en" hidden>
<h1>Tiny Vanya Audiobook Studio</h1>
<p>Local audiobook narration with <b>region23/tiny-vanya</b> on CPU via ONNX Runtime. Your text never leaves the machine.</p>
<h2>1. Downloaded automatically</h2>
<p>On first launch the app downloads the ONNX models (150 MB per voice) and FFmpeg into <code>models\\onnx\\</code> and <code>runtime\\ffmpeg\\</code>. Progress appears in the top-right corner.</p>
<h2>2. Books and output</h2>
<p>Put <code>.txt</code>, <code>.fb2</code> or <code>.fb2.zip</code> files into <code>books_in\\</code>. Finished MP3s appear in <code>books_out\\</code>, one per chapter, in a subfolder per book.</p>
<h2>3. Voice</h2>
<p>Two fixed voices: <code>M1</code> (male) and <code>F1</code> (female). No voice cloning. CPU/GPU switch: GPU mode enables <code>cudnn_conv1d_pad_to_nc1d=1</code> (without it CUDA is slower than CPU); if CUDA/cuDNN are unavailable the app falls back to CPU. Speed 1.2 and pitch shift −3 semitones are the defaults.</p>
<div class="box"><strong>Fixing reading:</strong> put <code>+</code> before a stressed vowel (<code>z+amok</code>), <code>^</code> before the word a question is about. Numbers, dates and English words are handled by the model.</div>
<h2>4. Launch</h2>
<p>Open <a href="http://127.0.0.1:8765">http://127.0.0.1:8765</a>. Settings are saved in your browser.</p>
<p><a href="https://github.com/region23/tiny-vanya">Model on Hugging Face</a> · weights: OpenRAIL, code: Apache-2.0. Please don't use the voices to impersonate real people.</p>
</div>

<script>
function setLang(lang){
  document.querySelectorAll('.lang-block').forEach(el => el.hidden = el.dataset.lang !== lang);
  document.querySelectorAll('.langbar button').forEach(b => b.classList.toggle('active', b.id === lang));
}
</script>
</body></html>
"""


def ensure_local_readme():
    """Создаёт README.html рядом с exe при первом запуске."""
    if not FROZEN:
        return
    target = ROOT / "README.html"
    marker = "<!-- tinyvanya-readme-v1 -->"
    try:
        if target.exists() and marker in target.read_text(encoding="utf-8"):
            return
        if target.exists():
            backup = ROOT / "README.old.html"
            if not backup.exists():
                target.replace(backup)
        target.write_text(LOCAL_README_HTML, encoding="utf-8")
    except Exception:
        pass


def start_async():
    threading.Thread(target=ensure_runtime, daemon=True, name="runtime-download").start()
