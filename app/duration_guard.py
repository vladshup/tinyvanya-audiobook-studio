"""Duration Guard: подавление аномальных пауз в дефисных словах.

Алгоритм адаптирован из Tiny-Vanya-GUI 0.3 (azimutspb, идея TV-23):
патчим ONNX-граф, добавляя вход `duration_scale`, ищем по RMS длинные
тихие участки внутри дефисного слова и повторяем синтез с укороченными
длительностями. Фонемы и ударения не меняются.
"""
import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from config import RUNTIME_DIR

PATCH_VERSION = "tv23_durscale_v1"
GUARD_INPUT = "duration_scale"
_SONORANTS = frozenset({"j", "m", "mʲ", "n", "nʲ", "r", "rʲ", "l", "ɭ", "ɭʲ"})

_thread_locks_guard = threading.Lock()
_thread_locks = {}


def cache_dir() -> Path:
    return RUNTIME_DIR / "onnx_duration_cache"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _patch_onnx_duration_scale(src: Path, dst: Path, expected_inputs: list[str]):
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(src), load_external_data=True)
    graph = model.graph
    if any(inp.name == GUARD_INPUT for inp in graph.input):
        raise ValueError(f"в модели уже есть вход {GUARD_INPUT!r}")
    tokens = next((inp for inp in graph.input if inp.name == "tokens"), None)
    if tokens is None:
        raise ValueError("в ONNX-графе нет входа 'tokens'")
    dims = tokens.type.tensor_type.shape.dim
    if len(dims) != 2:
        raise ValueError("неожиданная размерность входа 'tokens'")
    token_dim = dims[1].dim_param or "tokens"

    matches = [(i, node) for i, node in enumerate(graph.node)
               if node.op_type == "Div" and "speed" in node.input]
    if len(matches) != 1 or len(matches[0][1].output) != 1:
        raise ValueError("не найден единственный узел Div(speed)")
    div_idx, div_node = matches[0]
    div_out = div_node.output[0]
    consumers = [n for n in graph.node if div_out in n.input]
    if len(consumers) != 1 or consumers[0].op_type != "Round" or consumers[0].input[0] != div_out:
        raise ValueError("ожидался единственный потребитель Round")
    round_node = consumers[0]

    graph.input.append(helper.make_tensor_value_info(
        GUARD_INPUT, TensorProto.FLOAT, [1, token_dim]))
    mul_out = "/duration_scale/Mul_output_0"
    mul = helper.make_node("Mul", [div_out, GUARD_INPUT], [mul_out], name="/duration_scale/Mul")
    nodes = list(graph.node)
    nodes.insert(div_idx + 1, mul)
    round_node.input[0] = mul_out
    del graph.node[:]
    graph.node.extend(nodes)

    actual = [inp.name for inp in graph.input]
    if actual != expected_inputs:
        raise ValueError(f"неожиданные входы после патча: {actual}")

    tmp = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex}.onnx.tmp")
    try:
        onnx.save(model, str(tmp))
        onnx.checker.check_model(str(tmp))
        sha = _sha256_file(tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return sha, [out.name for out in graph.output]


@contextmanager
def _lock_file(path: Path, timeout: float = 120.0):
    key = os.path.normcase(os.path.abspath(str(path)))
    with _thread_locks_guard:
        tlock = _thread_locks.get(key)
        if tlock is None:
            tlock = threading.Lock()
            _thread_locks[key] = tlock
    with tlock:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_CREAT | os.O_RDWR)
        handle = os.fdopen(fd, "r+b", buffering=0)
        locked = False
        try:
            if os.fstat(fd).st_size == 0:
                handle.seek(0)
                handle.write(b"0")
            if os.name == "nt":
                import msvcrt
                deadline = time.monotonic() + timeout
                while True:
                    try:
                        handle.seek(0)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"таймаут блокировки {path}") from None
                        time.sleep(0.05)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX)
                locked = True
            yield
        finally:
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt
                        handle.seek(0)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            handle.close()


def _cache_valid(onnx_path: Path, meta_path: Path, src_sha: str, expected: list[str]) -> bool:
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (meta.get("patch_version") == PATCH_VERSION
                and meta.get("src_sha256") == src_sha
                and meta.get("expected_inputs") == expected
                and meta.get("dst_sha256") == _sha256_file(onnx_path))
    except (OSError, ValueError):
        return False


def prepare(model_path: Path, config: dict) -> tuple[Path | None, str]:
    """Подготовить патченную копию ONNX; при ошибке вернуть (None, причина)."""
    try:
        src = Path(model_path)
        src_sha = _sha256_file(src)
        target = cache_dir()
        target.mkdir(parents=True, exist_ok=True)
        stem = f"{src.stem}.{PATCH_VERSION}.{src_sha}"
        onnx_path = target / f"{stem}.onnx"
        meta_path = target / f"{stem}.meta.json"
        expected = list(config["inputs"]) + [GUARD_INPUT]
        with _lock_file(target / f"{stem}.lock"):
            if _cache_valid(onnx_path, meta_path, src_sha, expected):
                return onnx_path, "cache hit"
            sha, outputs = _patch_onnx_duration_scale(src, onnx_path, expected)
            payload = {
                "patch_version": PATCH_VERSION,
                "src_sha256": src_sha,
                "dst_sha256": sha,
                "expected_inputs": expected,
                "expected_outputs": outputs,
            }
            meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return onnx_path, "rebuilt"
    except Exception as exc:  # недоступность патча не ломает озвучивание
        return None, f"недоступен ({exc})"


def _frame_rms(wave: np.ndarray, hop: int) -> np.ndarray:
    frames = len(wave) // hop
    if frames <= 0:
        return np.zeros((0,), dtype=np.float32)
    block = wave[:frames * hop].reshape(frames, hop).astype(np.float32, copy=False)
    return np.sqrt(np.mean(block * block, axis=1))


def _compute_sil_threshold(rms: np.ndarray, prosody) -> float:
    if len(rms) == 0:
        return 0.01
    ref = None
    if prosody is not None and len(prosody) == len(rms):
        voiced = rms[prosody[:, 1] > 0.5]
        if voiced.size:
            ref = float(np.median(voiced))
    if ref is None or ref <= 0:
        active = rms[rms >= 0.02]
        ref = float(np.percentile(active, 75)) if active.size else 0.15
    return min(0.015, max(0.005, 0.06 * ref))


def _max_low_rms_run(rms: np.ndarray, start: int, end: int, thresh: float) -> int:
    best = cur = 0
    for value in rms[start:end]:
        if value < thresh:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _token_frame_starts(durations: list[int]) -> list[int]:
    starts, pos = [], 0
    for dur in durations:
        starts.append(pos)
        pos += int(dur)
    return starts


def _detect_anomalies(phones, durations: list[int], rms: np.ndarray,
                      thresh: float, windows: list[tuple], speed: float) -> dict[int, float]:
    from tiny_vanya import text as frontend

    vowels = getattr(frontend, "BILINGUAL_VOWEL_SET", frontend.VOWEL_SET)
    eligible = vowels | _SONORANTS
    starts = _token_frame_starts(durations)
    targets = {}
    for _wi, (ws, we), indices in windows:
        first = starts[ws]
        last = starts[we - 1] + int(durations[we - 1])
        if (last - first) * speed < 20.0:
            continue
        # тихие промеры по всему слову: пауза часто лежит на границе двух
        # фонем, поштучный замер её не видит
        runs, run = [], 0
        for frame in range(first, last):
            if rms[frame] < thresh:
                run += 1
            else:
                if run:
                    runs.append((frame - run, frame))
                run = 0
        if run:
            runs.append((last - run, last))
        for lo, hi in runs:
            if (hi - lo) * speed < 6.0 or lo == first or hi == last:
                continue  # тишина на краях слова — это границы фразы, не огрех
            hit = [i for i in indices
                   if phones.symbols[i] in eligible and int(durations[i]) >= 10
                   and starts[i] < hi and starts[i] + int(durations[i]) > lo]
            for idx in hit:
                dur = int(durations[idx])
                inside = min(hi, starts[idx] + dur) - max(lo, starts[idx])
                wanted = max(4.0, dur - inside + 4.0 / speed)
                scale = max(0.15, min(0.85, wanted / float(dur)))
                targets[idx] = min(scale, targets.get(idx, 1.0))
    return targets


def _valid_durations(raw, count: int) -> list[int]:
    if not isinstance(raw, np.ndarray) or raw.ndim != 2 or raw.shape != (1, count):
        raise RuntimeError("ONNX returned invalid durations")
    if not np.issubdtype(raw.dtype, np.integer) or raw.dtype == np.bool_:
        raise RuntimeError("ONNX returned invalid durations")
    durations = raw[0].tolist()
    if any(d < 0 for d in durations):
        raise RuntimeError("ONNX returned invalid durations")
    return durations


def _accept_retry(phones, dur1, wave1, rms1, dur2, wave2, pros2,
                  targets, windows, hop, speed, max_frames, thresh) -> bool:
    count = len(phones.ids)
    if count <= 0 or not targets or hop <= 0 or speed <= 0 or max_frames <= 0:
        return False
    if len(dur1) != count or len(dur2) != count:
        return False
    total1, total2 = sum(dur1), sum(dur2)
    if total1 <= 0 or total1 >= max_frames or total2 <= 0 or total2 >= max_frames:
        return False
    if wave1.shape != (1, total1 * hop) or wave2.shape != (1, total2 * hop):
        return False
    if not (np.isfinite(wave1).all() and np.isfinite(wave2).all()):
        return False
    rms2 = _frame_rms(wave2[0], hop)
    if rms2.shape != (total2,) or not np.isfinite(rms2).all():
        return False
    if pros2 is not None and (pros2.ndim != 2 or pros2.shape != (total2, 2)):
        return False
    for idx, (d1, d2) in enumerate(zip(dur1, dur2)):
        if idx not in targets and d1 != d2:
            return False
    starts1, starts2 = _token_frame_starts(dur1), _token_frame_starts(dur2)
    minimum = max(3, int(round(4.0 / speed)))
    for idx in targets:
        d1, d2 = dur1[idx], dur2[idx]
        # тишина могла лежать на границе фонем, поэтому проверяем её не по
        # отдельному токену, а окном слова ниже
        if d2 < minimum or d2 >= d1:
            return False
    slack = int(round(6.0 / speed))
    targeted = {(ws, we) for _wi, (ws, we), idxs in windows if any(i in targets for i in idxs)}
    for ws, we in targeted:
        w1 = _max_low_rms_run(rms1, starts1[ws], starts1[we - 1] + dur1[we - 1], thresh)
        w2 = _max_low_rms_run(rms2, starts2[ws], starts2[we - 1] + dur2[we - 1], thresh)
        if w2 >= w1 or w2 * speed > max(8.0, 0.5 * w1 * speed):
            return False
        for ws2, we2 in ((max(0, ws - 2), ws + 1), (we - 1, min(count, we + 2))):
            if ws2 >= we2:
                continue
            a = _max_low_rms_run(rms1, starts1[ws2], starts1[we2 - 1] + dur1[we2 - 1], thresh)
            b = _max_low_rms_run(rms2, starts2[ws2], starts2[we2 - 1] + dur2[we2 - 1], thresh)
            if b > max(a + 2, slack):
                return False
    # прочие слова не должны стать тише
    for ws, we in phones.words:
        if (ws, we) in targeted:
            continue
        a = _max_low_rms_run(rms1, starts1[ws], starts1[we - 1] + dur1[we - 1], thresh)
        b = _max_low_rms_run(rms2, starts2[ws], starts2[we - 1] + dur2[we - 1], thresh)
        if b > max(a + 2, slack):
            return False
    return True


def speak_guarded(speech, text: str, *, voice: str, speed: float,
                  pitch_shift: float, pitch_range: float):
    """Синтез с `duration_scale`; при неудаче Second Pass остаётся первый."""
    import math
    from tiny_vanya.intonation import guarded
    from tiny_vanya.segments import shorter, utterances
    from tiny_vanya.text import NothingToPronounce, phonemize
    from pronunciation import finish_guard_collection, start_guard_collection

    speed, pitch_shift, pitch_range = float(speed), float(pitch_shift), float(pitch_range)
    if not (math.isfinite(speed) and 0.25 <= speed <= 4
            and math.isfinite(pitch_shift) and abs(pitch_shift) <= 0.6
            and math.isfinite(pitch_range) and 0 <= pitch_range <= 3):
        raise ValueError("недопустимые параметры синтеза")
    voice_id = speech.config["voices"].index(voice)
    limit = speech.config["max_tokens"] - 12
    hop = speech.config["hop"]
    max_frames = speech.config["max_frames"]
    output = []

    def run_once(phones, scale):
        feed = {
            "tokens": np.asarray([phones.ids], dtype=np.int64),
            "stress": np.asarray([phones.stress], dtype=np.int64),
            "voice": np.asarray([voice_id], dtype=np.int64),
            "speed": np.asarray([speed], dtype=np.float32),
            "pitch_shift": np.asarray([0.0 if speech.pitch_control else pitch_shift], dtype=np.float32),
            "pitch_range": np.asarray([pitch_range], dtype=np.float32),
            GUARD_INPUT: np.asarray(scale, dtype=np.float32),
        }
        if speech.pitch_control:
            base = [0.0] * len(phones)
            feed["pitch_offset"] = np.asarray([[v + pitch_shift for v in base]], dtype=np.float32)
        raw = speech.session.run(None, feed)
        prosody = raw[2] if len(raw) > 2 else None
        if isinstance(prosody, np.ndarray) and prosody.ndim == 3 and prosody.shape[0] == 1:
            prosody = prosody[0]  # ORT отдаёт (1, frames, 2), а не (frames, 2)
        return raw[0], _valid_durations(raw[1], len(phones)), prosody

    def pronounce(piece, collected):
        start_guard_collection()
        try:
            phones = phonemize(piece, pronunciations=speech.pronunciations,
                               frontend_name=speech.frontend)
        except NothingToPronounce:
            return
        finally:
            detected = finish_guard_collection()
        collected.extend(detected)
        if phones.unknown:
            raise ValueError(f"нет фонем в словаре: {', '.join(sorted(set(phones.unknown)))}")
        if len(phones) > limit:
            # каждому подкуску — свой список collected, иначе длина перестанет
            # совпадать с phones.words и окна дефисных слов перестанут строиться
            for part in shorter(piece):
                pronounce(part, [])
            return

        ones = np.ones((1, len(phones)), dtype=np.float32)
        audio1, dur1, pros1 = run_once(phones, ones)
        frames1 = sum(dur1)
        if frames1 >= max_frames:
            for part in shorter(piece):
                pronounce(part, [])
            return
        if frames1 < 1 or audio1.shape != (1, frames1 * hop) or not np.isfinite(audio1).all():
            raise RuntimeError("ONNX returned invalid audio")

        current_audio, current_dur = audio1, dur1
        windows = []
        if collected and len(collected) == len(phones.words):
            for wi, is_hyphen in enumerate(collected):
                if not is_hyphen:
                    continue
                ws, we = phones.words[wi]
                indices = list(range(ws, we))
                if indices:
                    windows.append((wi, (ws, we), indices))
        if windows:
            rms1 = _frame_rms(audio1[0], hop)
            thresh = _compute_sil_threshold(rms1, pros1)
            targets = _detect_anomalies(phones, dur1, rms1, thresh, windows, speed)
            if targets:
                scaled = ones.copy()
                for idx, value in targets.items():
                    scaled[0, idx] = np.float32(value)
                try:
                    audio2, dur2, pros2 = run_once(phones, scaled)
                    if _accept_retry(phones, dur1, audio1, rms1, dur2, audio2, pros2,
                                     targets, windows, hop, speed, max_frames, thresh):
                        current_audio, current_dur = audio2, dur2
                except Exception:
                    pass  # безопасный откат на первый проход

        if speech.guard_questions:
            def with_offset(offset):
                return run_once(phones, ones if not targets else scaled)

            try:
                audio_p, dur_p, _ = guarded(piece, phones, with_offset)
                if 1 <= sum(dur_p) < max_frames and audio_p.shape == (1, sum(dur_p) * hop):
                    current_audio, current_dur = audio_p, dur_p
            except Exception:
                pass
        output.append(current_audio[0])

    for chunk in utterances(text):
        pronounce(chunk, [])
    if not output:
        raise NothingToPronounce("в тексте нет произносимых слов")
    wave = np.concatenate(output)
    peak = float(np.abs(wave).max())
    return wave * (0.99 / peak) if peak > 0.99 else wave
