"""Генерация речи через tiny-vanya ONNX (CPU) и конвертация в MP3 через FFmpeg."""
import re
import subprocess
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from config import FFMPEG, VOICE_MODELS

_QUOTED = re.compile(r"'([^']+)'")


def _is_markup_error(exc: Exception) -> bool:
    """Ошибки разметки +/^ — их можно обойти, в отличие от ошибок модели."""
    if type(exc).__name__ == "UnsupportedAccent":
        return True
    if not isinstance(exc, ValueError):
        return False
    msg = str(exc)
    return any(part in msg for part in ("ударение", "дефисное слово", "произношения"))


def _clean_markup(text: str, exc: Exception) -> tuple[str, str | None]:
    """Снимает неподдержанное ударение с конкретного слова, остальную разметку сохраняет."""
    match = _QUOTED.search(str(exc))
    bad = match.group(1) if match else None
    if bad and "+" in bad:
        cleaned = text.replace(bad, bad.replace("+", ""))
        if cleaned != text:
            return cleaned, bad
    return text.replace("+", ""), None


class VoiceEngine:
    """Держит один загруженный ONNX-граф; Voice меняется только между задачами."""

    def __init__(self):
        self._speech = None
        self._voice = None
        self._threads = None
        self.sample_rate = 24000
        self.last_warning: str | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> str | None:
        return self._voice if self._speech is not None else None

    def _load(self, voice: str, threads: int):
        onnx, meta = VOICE_MODELS[voice]
        if not onnx.is_file() or not meta.is_file():
            raise RuntimeError(
                f"нет модели для голоса {voice} ({onnx.name}). "
                "Дождитесь загрузки моделей или запустите tools\\fetch_models.ps1."
            )
        if self._speech is None or self._voice != voice or self._threads != threads:
            # Импорт отложен: сервер стартует даже если пакет tiny-vanya ещё не установлен.
            from tiny_vanya.onnx_infer import Speech

            self._speech = Speech(onnx, threads=threads)
            self._voice = voice
            self._threads = threads
            self.sample_rate = int(self._speech.config.get("sample_rate", 24000))
        return self._speech

    def speak(self, text: str, voice: str, threads: int,
              speed: float, pitch_shift: float, pitch_range: float) -> np.ndarray:
        """Возвращает float32-массив; модель сама режет слишком длинные фразы."""
        self.last_warning = None
        warnings = []
        current = text
        with self._lock:
            speech = self._load(voice, threads)
            # В куске может быть несколько неподдержанных меток: снимаем их
            # по одной и повторяем синтез, пока текст не станет приемлемым.
            for _ in range(12):
                try:
                    audio = speech.speak(current, voice=voice, speed=speed,
                                         pitch_shift=pitch_shift, pitch_range=pitch_range)
                    if warnings:
                        self.last_warning = "; ".join(warnings)
                    return audio
                except Exception as exc:
                    if not _is_markup_error(exc):
                        raise
                    cleaned, bad = _clean_markup(current, exc)
                    if cleaned == current:
                        raise
                    warnings.append(
                        f"ударение не принято моделью ({exc}); снято"
                        + (f" с {bad!r}" if bad else " +")
                    )
                    current = cleaned
            raise RuntimeError("слишком много неподдержанных знаков ударения в куске")


# Один движок на процесс: модель загружается один раз, а не на каждый кусок.
engine = VoiceEngine()


def write_wav(audio: np.ndarray, wav: Path, sample_rate: int):
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), audio, sample_rate, subtype="PCM_16")


def to_mp3(wav: Path, mp3: Path, mode: str = "cbr", kbps: int = 128, vbr_q: int = 4):
    ffmpeg = str(FFMPEG) if FFMPEG.is_file() else "ffmpeg"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(wav)]
    if mode == "vbr":
        cmd += ["-codec:a", "libmp3lame", "-q:a", str(vbr_q)]
    else:
        cmd += ["-codec:a", "libmp3lame", "-b:a", f"{kbps}k"]
    cmd.append(str(mp3))
    subprocess.run(cmd, check=True)
