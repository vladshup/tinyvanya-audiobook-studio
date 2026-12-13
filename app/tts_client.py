"""Генерация речи через tiny-vanya ONNX (CPU/GPU) и конвертация в MP3 через FFmpeg."""
import json
import os
import re
import subprocess
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

import duration_guard as dg
from config import BUNDLE_DIR, FFMPEG, FROZEN, VOICE_MODELS
from pronunciation import (DICT_PATH, ensure_dictionary, install as install_pronunciation,
                           load_dictionary, normalize_chunk_stress, set_particle_to)

# CUDA/cuDNN DLL лежат в корне onefile-бандла — Windows должна их найти.
if FROZEN:
    os.environ["PATH"] = str(BUNDLE_DIR) + os.pathsep + os.environ.get("PATH", "")

_QUOTED = re.compile(r"'([^']+)'")
_voice_model_mode = "single"


def set_voice_model_mode(mode: str) -> None:
    """Одна сессия с voice=M1/F1 или две сессии m1.onnx/f1.onnx."""
    global _voice_model_mode
    _voice_model_mode = "two" if mode == "two" else "single"


def _replace_word(text: str, bare: str, replacement: str) -> str:
    """Меняет слово, допуская знаки ударения внутри него (ко+е-то, кое-т+о)."""
    pattern = r"\b" + r"\+?".join(re.escape(ch) for ch in bare) + r"\b"
    return re.sub(pattern, replacement, text, flags=re.IGNORECASE)
# Без этого флага ORT гонит 23 одномерные depthwise-свёртки [384,1,7] через
# общий 2D-путь cuDNN, и CUDA работает медленнее CPU. С флагом — в разы быстрее.
CUDA_OPTIONS = {
    "cudnn_conv1d_pad_to_nc1d": "1",
    # EXHAUSTIVE (по умолчанию) стоит на первом вызове минуты: HEURISTIC даёт
    # тот же результат без длинного прогрева алгоритмов cuDNN.
    "cudnn_conv_algo_search": "HEURISTIC",
}


def _is_markup_error(exc: Exception) -> bool:
    """Ошибки разметки +/^ — их можно обойти, в отличие от ошибок модели."""
    if type(exc).__name__ == "UnsupportedAccent":
        return True
    if not isinstance(exc, ValueError):
        return False
    msg = str(exc)
    return any(part in msg for part in ("ударение", "дефисное слово", "произношения"))


def _clean_markup(text: str, exc: Exception) -> tuple[str, str]:
    """Снимает неподдержанное ударение с конкретного слова, остальную разметку сохраняет."""
    msg = str(exc)
    match = _QUOTED.search(msg)
    bad = match.group(1) if match else None
    bare = bad.replace("+", "") if bad else None

    # Модель не знает слова «кое-то/кое-либо» даже без ударений — читаем их
    # как полные формы «какое-то/какое-либо», которые в словаре есть.
    if bare and bare.lower().startswith("кое-") and "неподдерживаемое дефисное слово" in msg:
        replacement = "какое-" + bare[4:]
        cleaned = _replace_word(text, bare, replacement)
        if cleaned != text:
            return cleaned, f"{bad!r} заменено на {replacement!r}"

    if bad and "+" in bad:
        cleaned = text.replace(bad, bad.replace("+", ""))
        if cleaned != text:
            return cleaned, f"снято с {bad!r}"
    return text.replace("+", ""), "снято + со всего куска"


def _make_speech(model: Path, threads: int, device: str):
    """Speech с выбором ExecutionProvider (в upstream жёстко задан CPU)."""
    import onnxruntime as ort
    from tiny_vanya.onnx_infer import Speech as BaseSpeech, _mismatch
    from tiny_vanya.text import FRONTENDS, frontend_fingerprint, frontend_identity

    class DeviceSpeech(BaseSpeech):
        def __init__(self, model, threads, device):
            self.config = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
            self.pronunciations = self.config.get("pronunciations")
            self.frontend = self.config.get("frontend", FRONTENDS[int(self.pronunciations is not None)])
            if self.frontend == "espeak":
                self.frontend = FRONTENDS[int(self.pronunciations is not None)]
            if self.config["frontend_fingerprint"] != frontend_fingerprint(self.pronunciations, self.frontend):
                raise ValueError(_mismatch(self.config, frontend_identity(self.pronunciations, self.frontend)))

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            if device == "GPU":
                # ORT 1.21+: явная предзагрузка CUDA/cuDNN DLL из пакетов nvidia-*.
                if hasattr(ort, "preload_dlls"):
                    try:
                        ort.preload_dlls(directory=str(BUNDLE_DIR) if FROZEN else "")
                    except Exception:
                        pass
                providers = [("CUDAExecutionProvider", CUDA_OPTIONS), "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
            actual_inputs = [item.name for item in self.session.get_inputs()]
            expected_inputs = list(self.config["inputs"])
            extra = [name for name in actual_inputs if name not in expected_inputs]
            if (any(name not in actual_inputs for name in expected_inputs)
                    or extra not in ([], ["duration_scale"])):
                raise ValueError("expected a matching inference graph exported without --external-noise")
            self.pitch_control = "pitch_offset" in self.config["inputs"]
            self.guard_questions = self.pitch_control

    return DeviceSpeech(model, threads=threads, device=device)


def available_providers() -> list[str]:
    """Импорт отложен: сервер стартует даже без onnxruntime."""
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


class VoiceEngine:
    """Держит один загруженный ONNX-граф; голос/устройство меняются между задачами."""

    def __init__(self):
        self._speech = None
        self._voice = None
        self._threads = None
        self._device = None
        self._key = None
        self.guard_active = False
        self.guard_status = "выкл"
        self.sample_rate = 24000
        self.last_warning: str | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> str | None:
        return self._voice if self._speech is not None else None

    @property
    def device(self) -> str | None:
        return self._device

    def _load(self, voice: str, threads: int, device: str,
              duration_guard_on: bool, particle_to: bool):
        onnx, meta = VOICE_MODELS[voice]
        if not onnx.is_file() or not meta.is_file():
            raise RuntimeError(
                f"нет модели для голоса {voice} ({onnx.name}). "
                "Дождитесь загрузки моделей или запустите tools\\fetch_models.ps1."
            )
        effective, fallback = device, None
        if device == "GPU" and "CUDAExecutionProvider" not in available_providers():
            effective = "CPU"
            fallback = "CUDAExecutionProvider недоступен (нужен onnxruntime-gpu + CUDA/cuDNN), используется CPU"
        key = (voice, threads, effective, bool(duration_guard_on), bool(particle_to))
        guard_warning = None
        if self._speech is None or self._key != key:
            # Словарь произношения ставится один раз до первой сессии; он убирает
            # паузы на дефисах у слов из dic.txt и снимает ошибки ударений.
            set_particle_to(bool(particle_to))
            install_pronunciation(load_dictionary(ensure_dictionary()))
            model_for_speech = onnx
            self.guard_active, self.guard_status = False, "выкл"
            if duration_guard_on:
                config = json.loads(meta.read_text(encoding="utf-8"))
                cached, status = dg.prepare(onnx, config)
                if cached is not None:
                    model_for_speech = cached
                    cached.with_suffix(".json").write_text(
                        meta.read_text(encoding="utf-8"), encoding="utf-8")
                    self.guard_active, self.guard_status = True, status
                else:
                    guard_warning = f"Duration Guard {status}; обычный синтез"
            self._speech = _make_speech(model_for_speech, threads, effective)
            self._voice, self._threads, self._device, self._key = voice, threads, effective, key
            self.sample_rate = int(self._speech.config.get("sample_rate", 24000))
        return self._speech, effective, fallback, guard_warning

    def speak(self, text: str, voice: str, threads: int,
              speed: float, pitch_shift: float, pitch_range: float,
              device: str = "CPU", duration_guard: bool = True,
              particle_to: bool = False, speak_voice: str | None = None) -> np.ndarray:
        """Возвращает float32-массив; модель сама режет слишком длинные фразы."""
        self.last_warning = None
        warnings = []
        target_voice = speak_voice or voice
        model_voice = target_voice if _voice_model_mode == "two" else voice
        current = normalize_chunk_stress(text)
        with self._lock:
            speech, _, fallback, guard_warning = self._load(
                model_voice, threads, device, duration_guard, particle_to)
            if fallback:
                warnings.append(fallback)
            if guard_warning:
                warnings.append(guard_warning)

            def synthesize(value):
                if self.guard_active:
                    return dg.speak_guarded(
                        speech, value, voice=target_voice, speed=speed,
                        pitch_shift=pitch_shift, pitch_range=pitch_range)
                return speech.speak(value, voice=target_voice, speed=speed,
                                    pitch_shift=pitch_shift, pitch_range=pitch_range)

            # В куске может быть несколько неподдержанных меток: снимаем их
            # по одной и повторяем синтез, пока текст не станет приемлемым.
            for _ in range(12):
                try:
                    audio = synthesize(current)
                    if warnings:
                        self.last_warning = "; ".join(warnings)
                    return audio
                except Exception as exc:
                    if not _is_markup_error(exc):
                        raise
                    cleaned, note = _clean_markup(current, exc)
                    if cleaned == current:
                        raise
                    warnings.append(f"ударение не принято моделью ({exc}); {note}")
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
