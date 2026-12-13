"""Пути и дефолты. Работает и из исходников, и внутри PyInstaller onefile."""
import os
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))

# Меняется только при сборке нового релиза; UI берёт его с /api/version.
APP_VERSION = "0.1.11"

# TINYVANYA_HOME позволяет указать, где лежат models/ и books_* (для dev-запуска)
ROOT = Path(os.environ.get("TINYVANYA_HOME", str(Path(sys.executable).parent if FROZEN
                                                  else Path(__file__).resolve().parent.parent)))
MODELS_DIR = ROOT / "models"
ONNX_DIR = MODELS_DIR / "onnx"
BOOKS_IN = ROOT / "books_in"
BOOKS_OUT = ROOT / "books_out"

# Приложение создаёт рабочие папки при первом запуске.
for _d in (MODELS_DIR, ONNX_DIR, BOOKS_IN, BOOKS_OUT):
    _d.mkdir(parents=True, exist_ok=True)

# Runtime (только FFmpeg — ONNX Runtime идёт вместе с Python-пакетом tiny-vanya).
RUNTIME_DIR = Path(os.environ.get("TINYVANYA_RUNTIME", str(ROOT / "runtime")))
FFMPEG_DIR = RUNTIME_DIR / "ffmpeg"
FFMPEG = FFMPEG_DIR / "ffmpeg.exe"

STATIC_DIR = BUNDLE_DIR / "static" if FROZEN else Path(__file__).resolve().parent / "static"

# У Tiny Vanya два фиксированных голоса, каждый со своей ONNX-графой.
VOICE_MODELS = {
    "M1": (ONNX_DIR / "m1.onnx", ONNX_DIR / "m1.json"),
    "F1": (ONNX_DIR / "f1.onnx", ONNX_DIR / "f1.json"),
}

# Дефолты из модели v0.4.12 (скорость 1.2 и сдвиг тона -3 полутона звучат естественнее).
DEFAULTS = {
    "voice": "M1",
    "device": "CPU",
    "duration_guard": True,
    "particle_to": False,
    "autofill_dict": True,
    "demagog": True,
    "dialog_voices": True,
    "alternate_dialog": False,
    "voice_mode": "single",
    "threads": 4,
    "speed": 1.0,
    "pitch_shift": 0.0,
    "pitch_range": 1.0,
    "chunk_chars": 900,
    "mp3_mode": "cbr",
    "mp3_kbps": 128,
    "mp3_vbr_q": 4,
    "skip_existing": True,
}
