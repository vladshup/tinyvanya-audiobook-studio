"""Очередь задач озвучивания и прогресс для веб-UI."""
import re
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from book_parser import discover, parse_book
from dialogues import split_voiced
from config import DEFAULTS
from pronunciation import autofill_dictionary, extract_candidates
from tts_client import (available_providers, engine, set_voice_model_mode,
                        to_mp3, write_wav)

INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _split_sentences(text: str, limit: int) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
    parts, cur = [], ""
    for s in sentences:
        if len(s) > limit:
            if cur:
                parts.append(cur)
                cur = ""
            # очень длинное предложение — режем по границе слов
            for i in range(0, len(s), limit):
                parts.append(s[i:i + limit])
            continue
        if cur and len(cur) + len(s) + 1 > limit:
            parts.append(cur)
            cur = ""
        cur = (cur + " " + s).strip()
    if cur:
        parts.append(cur)
    return parts


def split_for_tts(text: str, limit: int = 900) -> list[str]:
    """Режем главу на куски по абзацам/предложениям — только для прогресса и ETA.

    Сама модель тоже умеет дробить длинный текст, но куски дают нормальную
    детализацию прогресса и позволяют пропускать «пустые» фрагменты.
    """
    text = text.strip()
    if not text:
        return []
    limit = max(200, int(limit))
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    parts, cur = [], ""
    for p in paras:
        if len(p) > limit:
            if cur:
                parts.append(cur)
                cur = ""
            parts.extend(_split_sentences(p, limit))
            continue
        if cur and len(cur) + len(p) + 2 > limit:
            parts.append(cur)
            cur = ""
        cur = (cur + "\n\n" + p).strip()
    if cur:
        parts.append(cur)
    return parts or [text]


def safe_name(s: str, limit: int = 70) -> str:
    s = INVALID.sub("", s).strip().strip(".")
    return (s[:limit] or "chapter").replace("\n", " ")


class JobManager:
    def __init__(self):
        self.state = {
            "status": "idle", "book": "", "chapter": "", "index": 0,
            "total": 0, "done": 0, "skipped": 0, "log": [],
            "chunks_total": 0, "chunks_done": 0,
            "process_seconds": 0.0, "audio_seconds": 0.0, "rtf": None,
            "eta_seconds": None,
        }
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    def _log(self, msg: str):
        with self._lock:
            self.state["log"].append(f"{datetime.now():%H:%M:%S}  {msg}")
            self.state["log"] = self.state["log"][-200:]

    def status(self):
        with self._lock:
            s = dict(self.state, log=list(self.state["log"]))
        if s["status"] in ("starting", "running"):
            done = s["chunks_done"]
            remaining = max(0, s["chunks_total"] - done)
            s["eta_seconds"] = (s["process_seconds"] / done * remaining) if done else None
        if s["audio_seconds"] > 0:
            s["rtf"] = s["process_seconds"] / s["audio_seconds"]
        return s

    def cancel(self):
        self._cancel.set()
        self._log("отмена запрошена")

    def busy(self):
        return self.state["status"] in ("starting", "running")

    def start(self, cfg: dict):
        if self.busy():
            return False, "уже идёт задача"
        self._cancel.clear()
        with self._lock:
            self.state.update(status="starting", book="", chapter="", index=0,
                              total=0, done=0, skipped=0, log=[],
                              chunks_total=0, chunks_done=0,
                              process_seconds=0.0, audio_seconds=0.0,
                              rtf=None, eta_seconds=None)
        threading.Thread(target=self._run, args=(cfg,), daemon=True).start()
        return True, "started"

    def _run(self, cfg: dict):
        tmp = Path(tempfile.mkdtemp(prefix="tinyvanya_tts_"))
        try:
            voice = cfg.get("voice", DEFAULTS["voice"])
            dialog_voices = bool(cfg.get("dialog_voices", DEFAULTS["dialog_voices"]))
            alternate_dialog = bool(cfg.get("alternate_dialog", DEFAULTS["alternate_dialog"]))
            set_voice_model_mode(cfg.get("voice_mode", DEFAULTS["voice_mode"]))
            threads = int(cfg.get("threads", DEFAULTS["threads"]))
            device = str(cfg.get("device", DEFAULTS["device"])).upper()
            if device == "GPU" and "CUDAExecutionProvider" not in available_providers():
                device = "CPU"
            self._log(f"движок: ONNX Runtime ({device}), голос {voice}, потоков {threads}")

            input_dir, output_dir = Path(cfg["input_dir"]), Path(cfg["output_dir"])
            files = discover(input_dir)
            if not files:
                raise RuntimeError(f"в {input_dir} нет .txt/.fb2/.zip")
            use_demagog = bool(cfg.get("demagog", DEFAULTS["demagog"]))
            books = [(f, parse_book(f, preprocess=use_demagog)) for f in files]
            if use_demagog:
                import demagog
                self._log(demagog.last_warning or "Demagog-RS: текст нормализован")
            # До синтеза пополняем словарь: для постфиксов и двойных слов без
            # готовой фонемной записи модель сама делает лишнюю паузу.
            if bool(cfg.get("autofill_dict", DEFAULTS["autofill_dict"])):
                words = set()
                for _, chapters in books:
                    for chapter in chapters:
                        words |= extract_candidates(chapter["text"])
                added = autofill_dictionary(words)
                if added:
                    self._log(f"словарь пополнен: {added} слов(а)")
            total = sum(len(cs) for _, cs in books)
            chunk_chars = int(cfg.get("chunk_chars") or DEFAULTS["chunk_chars"])

            def make_parts(text):
                if dialog_voices:
                    return split_voiced(text, chunk_chars, voice,
                                        alternate=alternate_dialog)
                return [(voice, p) for p in split_for_tts(text, chunk_chars)]

            chunks_total = sum(len(make_parts(ch["text"]))
                               for _, cs in books for ch in cs)
            with self._lock:
                self.state["total"] = total
                self.state["chunks_total"] = chunks_total
                self.state["status"] = "running"

            n = 0
            for path, chapters in books:
                if self._cancel.is_set():
                    break
                book_out = output_dir / safe_name(path.stem)
                book_out.mkdir(parents=True, exist_ok=True)
                with self._lock:
                    self.state["book"] = path.name
                self._log(f"книга: {path.name} — глав: {len(chapters)}")
                for ci, ch in enumerate(chapters, 1):
                    if self._cancel.is_set():
                        break
                    n += 1
                    title = ch["title"] or f"Глава {ci}"
                    with self._lock:
                        self.state.update(index=n, chapter=title[:80])
                    mp3 = book_out / f"{ci:03d}_{safe_name(title)}.mp3"
                    parts = make_parts(ch["text"])
                    if cfg.get("skip_existing") and mp3.exists() and mp3.stat().st_size > 1000:
                        with self._lock:
                            self.state["skipped"] += 1
                            self.state["done"] += 1
                            self.state["chunks_done"] += len(parts)
                        self._log(f"пропуск {mp3.name}")
                        continue

                    pieces = []
                    t0 = time.time()
                    for j, (part_voice, part) in enumerate(parts, 1):
                        if self._cancel.is_set():
                            break
                        try:
                            audio = engine.speak(
                                part, voice, threads,
                                float(cfg.get("speed", DEFAULTS["speed"])),
                                float(cfg.get("pitch_shift", DEFAULTS["pitch_shift"])),
                                float(cfg.get("pitch_range", DEFAULTS["pitch_range"])),
                                device=device,
                                duration_guard=bool(cfg.get("duration_guard", DEFAULTS["duration_guard"])),
                                particle_to=bool(cfg.get("particle_to", DEFAULTS["particle_to"])),
                                speak_voice=part_voice,
                            )
                        except Exception as e:
                            # Пустые фрагменты (одни знаки препинания) просто пропускаем.
                            if "произносимых слов" in str(e):
                                self._log(f"пропуск куска {j}: нет произносимых слов")
                            else:
                                raise
                        else:
                            pieces.append(np.asarray(audio, dtype=np.float32))
                            if engine.last_warning:
                                self._log(engine.last_warning)
                        with self._lock:
                            self.state["chunks_done"] += 1

                    if not pieces:
                        if self._cancel.is_set():
                            break
                        raise RuntimeError(f"в главе «{title}» не нашлось произносимого текста")

                    wav = tmp / f"{n:04d}.wav"
                    joined = np.concatenate(pieces)
                    write_wav(joined, wav, engine.sample_rate)
                    to_mp3(wav, mp3, mode=cfg.get("mp3_mode", "cbr"),
                           kbps=int(cfg.get("mp3_kbps", 128)),
                           vbr_q=int(cfg.get("mp3_vbr_q", 4)))
                    elapsed = time.time() - t0
                    audio_seconds = len(joined) / engine.sample_rate
                    wav.unlink(missing_ok=True)
                    with self._lock:
                        self.state["done"] += 1
                        self.state["process_seconds"] += elapsed
                        self.state["audio_seconds"] += audio_seconds
                    self._log(f"{mp3.name} — {len(parts)} кусков, {elapsed:.1f} с")
            with self._lock:
                self.state["status"] = "cancelled" if self._cancel.is_set() else "done"
            if self.state["audio_seconds"] > 0:
                rtf = self.state["process_seconds"] / self.state["audio_seconds"]
                self._log(f"RTF = {rtf:.3f}  (обработано {self.state['audio_seconds']:.0f} с аудио)")
            self._log("готово" if not self._cancel.is_set() else "отменено")
        except Exception as e:
            with self._lock:
                self.state["status"] = "error"
            self._log(f"ОШИБКА: {e}")
        finally:
            set_voice_model_mode("single")
            for f in tmp.glob("*.wav"):
                f.unlink(missing_ok=True)
