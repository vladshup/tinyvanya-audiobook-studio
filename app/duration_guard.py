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


_CONSONANT_GROUPS = (
    frozenset({"b", "p", "bʲ", "pʲ"}),
    frozenset({"d", "t", "dʲ", "tʲ"}),
    frozenset({"ɡ", "g", "k", "ɡʲ", "kʲ"}),
    frozenset({"v", "f", "vʲ", "fʲ"}),
    frozenset({"z", "s", "zʲ", "sʲ", "ʑ", "ɕ"}),
    frozenset({"ʒ", "ʃ", "ʐ", "ʂ", "ʒʲ"}),
    frozenset({"l", "ɭ", "ɭʲ", "lʲ"}),
    frozenset({"m", "mʲ"}),
    frozenset({"n", "nʲ"}),
    frozenset({"r", "rʲ"}),
    frozenset({"x", "xʲ", "h"}),
    frozenset({"ts", "tsʲ", "tɕ", "tʃ", "tʃʲ"}),
    frozenset({"dʒ", "dʒʲ"}),
    frozenset({"j"}),
)
_CONSONANT_GROUP_BY_PHONE = {phone: group for group in _CONSONANT_GROUPS for phone in group}


def _phones_compatible(actual, ref, vowel_set) -> bool:
    """Консервативная совместимость фонем без произвольной подмены согласных."""
    if actual == ref:
        return True
    if actual in vowel_set and ref in vowel_set:
        return True
    if actual in vowel_set or ref in vowel_set:
        return False
    group = _CONSONANT_GROUP_BY_PHONE.get(ref)
    if group is not None:
        return actual in group
    return actual.rstrip("ʲ") == ref.rstrip("ʲ")


def _find_hyphen_boundaries(word_syms, part_syms, vowel_set) -> list[int]:
    """Однозначные индексы начала правых частей дефисного слова или [] (fail-open)."""
    if not part_syms or len(part_syms) < 2 or any(not part for part in part_syms):
        return []
    concat_ref = tuple(phone for part in part_syms for phone in part)
    if len(word_syms) == len(concat_ref) and all(
            _phones_compatible(a, r, vowel_set)
            for a, r in zip(word_syms, concat_ref)):
        boundaries, offset = [], 0
        for part in part_syms[:-1]:
            offset += len(part)
            boundaries.append(offset)
        return boundaries
    if len(part_syms) == 2:
        left_ref, right_ref = part_syms
        v_left_ref = sum(1 for p in left_ref if p in vowel_set)
        v_right_ref = sum(1 for p in right_ref if p in vowel_set)
        v_actual = sum(1 for p in word_syms if p in vowel_set)
        tail_len = len(right_ref)
        if v_actual == v_left_ref + v_right_ref and 0 < tail_len < len(word_syms):
            b = len(word_syms) - tail_len
            if (sum(1 for p in word_syms[:b] if p in vowel_set) == v_left_ref
                    and all(_phones_compatible(a, r, vowel_set)
                            for a, r in zip(word_syms[b:], right_ref))):
                return [b]
    return []


def _align_hyphen_windows(phones, candidates) -> list[tuple]:
    """[(word_idx, (ws, we), sorted_window_indices), ...] с однозначным выравниванием."""
    if not candidates or not phones.words:
        return []
    from tiny_vanya import text as frontend
    if any(cand.get("opaque") for cand in candidates):
        return []
    vowel_set = getattr(frontend, "BILINGUAL_VOWEL_SET", frontend.VOWEL_SET)
    n_words = len(phones.words)
    n_cands = len(candidates)
    if n_cands > n_words:
        return []

    def matches_span(cand, span_idx):
        ws, we = phones.words[span_idx]
        return (phones.symbols[ws:we] == cand.get("syms")
                and phones.stress[ws:we] == cand.get("stress")
                and frontend.SP not in phones.symbols[ws:we])

    assignments = []
    if n_cands == n_words and all(matches_span(candidates[i], i) for i in range(n_words)):
        assignments = [(i, i) for i in range(n_words) if candidates[i].get("is_hyphen", True)]
    else:
        # Монотонное подпоследовательностное DP: допустимо только однозначное
        # сопоставление кандидатов со word spans.
        pref = [[False] * (n_words + 1) for _ in range(n_cands + 1)]
        for j in range(n_words + 1):
            pref[0][j] = True
        for i in range(1, n_cands + 1):
            cand = candidates[i - 1]
            for j in range(1, n_words + 1):
                pref[i][j] = pref[i][j - 1] or (pref[i - 1][j - 1] and matches_span(cand, j - 1))
        if not pref[n_cands][n_words]:
            return []
        suff = [[False] * (n_words + 1) for _ in range(n_cands + 1)]
        for j in range(n_words + 1):
            suff[n_cands][j] = True
        for i in range(n_cands - 1, -1, -1):
            cand = candidates[i]
            for j in range(n_words - 1, -1, -1):
                suff[i][j] = suff[i][j + 1] or (suff[i + 1][j + 1] and matches_span(cand, j))
        for i, cand in enumerate(candidates):
            if not cand.get("is_hyphen", True):
                continue
            possible = [j for j in range(n_words)
                        if matches_span(cand, j) and pref[i][j] and suff[i + 1][j + 1]]
            if len(possible) == 1:
                assignments.append((i, possible[0]))

    windows = []
    for cand_idx, matched_idx in assignments:
        cand = candidates[cand_idx]
        ws, we = phones.words[matched_idx]
        boundaries = _find_hyphen_boundaries(phones.symbols[ws:we],
                                             cand.get("part_syms"), vowel_set)
        if not boundaries:
            continue
        win = set()
        for b in boundaries:
            if b > 0:
                win.add(ws + b - 1)
            pos = ws + b
            while pos < we and phones.symbols[pos] not in vowel_set:
                win.add(pos)
                pos += 1
            if pos < we and phones.symbols[pos] in vowel_set:
                win.add(pos)
        if win:
            windows.append((matched_idx, (ws, we), sorted(win)))
    return windows


def _detect_anomalies(phones, durations: list[int], rms: np.ndarray,
                      thresh: float, windows: list[tuple], speed: float) -> dict[int, float]:
    """Точечные `duration_scale` только для аномальных гласных/сонорных на стыке."""
    from tiny_vanya import text as frontend
    vowels = getattr(frontend, "BILINGUAL_VOWEL_SET", frontend.VOWEL_SET)
    eligible = vowels | _SONORANTS
    starts = _token_frame_starts(durations)
    targets = {}
    for _wi, _span, indices in windows:
        for idx in indices:
            if phones.symbols[idx] not in eligible:
                continue
            dur = int(durations[idx])
            if dur < 10:
                continue
            max_sil = _max_low_rms_run(rms, starts[idx], starts[idx] + dur, thresh)
            if (dur * speed >= 20.0 and max_sil * speed >= 8.0
                    and max_sil / float(dur) >= 0.30):
                target = 12.0 if phones.stress[idx] == 1 else 11.0
                target_f = max(4.0, target / float(speed))
                targets[idx] = float(min(0.85, max(0.15, target_f / float(dur))))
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
    """Строгий gate приёмки 2-го прогона: телеметрия, non-target invariance, регрессии."""
    count = len(phones.ids)
    if count <= 0 or not targets or hop <= 0 or speed <= 0 or max_frames <= 0:
        return False
    if len(dur1) != count or len(dur2) != count:
        return False
    total1, total2 = sum(dur1), sum(dur2)
    if total1 <= 0 or total1 >= max_frames or total2 <= 0 or total2 >= max_frames:
        return False
    if wave1.shape != (total1 * hop,) or wave2.shape != (total2 * hop,):
        return False
    if not (np.isfinite(wave1).all() and np.isfinite(wave2).all()):
        return False
    if rms1.shape != (total1,) or not np.isfinite(rms1).all():
        return False
    if pros2 is not None and (pros2.ndim != 2 or pros2.shape != (total2, 2)
                              or not np.isfinite(pros2).all()):
        return False
    for idx, (d1, d2) in enumerate(zip(dur1, dur2)):
        if idx not in targets and d1 != d2:
            return False
    starts1, starts2 = _token_frame_starts(dur1), _token_frame_starts(dur2)
    rms2 = _frame_rms(wave2, hop)
    if rms2.shape != (total2,) or not np.isfinite(rms2).all():
        return False
    minimum = max(3, int(round(4.0 / speed)))
    for idx in targets:
        d1, d2 = dur1[idx], dur2[idx]
        if d2 < minimum or d2 >= d1:
            return False
        s1 = _max_low_rms_run(rms1, starts1[idx], starts1[idx] + d1, thresh)
        s2 = _max_low_rms_run(rms2, starts2[idx], starts2[idx] + d2, thresh)
        if s2 >= s1 or s2 * speed > 6.0:
            return False
    slack = int(round(6.0 / speed))
    targeted = [(ws, we) for _wi, (ws, we), idxs in windows
                if any(i in targets for i in idxs)]
    targeted_set = set(targeted)
    for ws, we in targeted:
        w1 = _max_low_rms_run(rms1, starts1[ws], starts1[we - 1] + dur1[we - 1], thresh)
        w2 = _max_low_rms_run(rms2, starts2[ws], starts2[we - 1] + dur2[we - 1], thresh)
        if w2 >= w1 or w2 * speed > max(8.0, 0.5 * w1 * speed):
            return False
        lb0, lb1 = max(0, ws - 2), ws + 1
        l1 = _max_low_rms_run(rms1, starts1[lb0], starts1[lb1 - 1] + dur1[lb1 - 1], thresh)
        l2 = _max_low_rms_run(rms2, starts2[lb0], starts2[lb1 - 1] + dur2[lb1 - 1], thresh)
        if l2 > max(l1 + 2, slack):
            return False
        rb0, rb1 = we - 1, min(count, we + 2)
        r1 = _max_low_rms_run(rms1, starts1[rb0], starts1[rb1 - 1] + dur1[rb1 - 1], thresh)
        r2 = _max_low_rms_run(rms2, starts2[rb0], starts2[rb1 - 1] + dur2[rb1 - 1], thresh)
        if r2 > max(r1 + 2, slack):
            return False
    # полная проверка всех нецелевых слов, нецелевых токенов и межсловных стыков
    for ws, we in phones.words:
        if (ws, we) not in targeted_set:
            w1 = _max_low_rms_run(rms1, starts1[ws], starts1[we - 1] + dur1[we - 1], thresh)
            w2 = _max_low_rms_run(rms2, starts2[ws], starts2[we - 1] + dur2[we - 1], thresh)
            if w2 > max(w1 + 2, slack):
                return False
        for idx in range(ws, we):
            if idx in targets:
                continue
            t1 = _max_low_rms_run(rms1, starts1[idx], starts1[idx] + dur1[idx], thresh)
            t2 = _max_low_rms_run(rms2, starts2[idx], starts2[idx] + dur2[idx], thresh)
            if t2 > max(t1 + 2, slack):
                return False
    for wi in range(len(phones.words) - 1):
        we_a = phones.words[wi][1]
        ws_b = phones.words[wi + 1][0]
        b0, b1 = max(0, we_a - 1), min(count, ws_b + 1)
        if b0 < b1:
            b1_run = _max_low_rms_run(rms1, starts1[b0], starts1[b1 - 1] + dur1[b1 - 1], thresh)
            b2_run = _max_low_rms_run(rms2, starts2[b0], starts2[b1 - 1] + dur2[b1 - 1], thresh)
            if b2_run > max(b1_run + 2, slack):
                return False
    return True


def speak_guarded(speech, text: str, *, voice: str, speed: float,
                  pitch_shift: float, pitch_range: float):
    """Синтез с `duration_scale`; при неудаче Second Pass остаётся первый."""
    import math
    from tiny_vanya.intonation import correction, question_kind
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

    def run_once(phones, scale, offset=None):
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
            base = offset if offset is not None else [0.0] * len(phones)
            feed["pitch_offset"] = np.asarray([[v + pitch_shift for v in base]], dtype=np.float32)
        raw = speech.session.run(None, feed)
        prosody = raw[2] if len(raw) > 2 else None
        if isinstance(prosody, np.ndarray) and prosody.ndim == 3 and prosody.shape[0] == 1:
            prosody = prosody[0]  # ORT отдаёт (1, frames, 2), а не (frames, 2)
        return raw[0], _valid_durations(raw[1], len(phones)), prosody

    def pronounce(piece):
        # каждое слово — своё событие; сбор сбрасывается на каждом куске,
        # включая рекурсивные подкуски (как сброс _DICT_LOCAL в GUI)
        start_guard_collection()
        try:
            phones = phonemize(piece, pronunciations=speech.pronunciations,
                               frontend_name=speech.frontend)
        except NothingToPronounce:
            return
        finally:
            candidates = finish_guard_collection()
        if phones.unknown:
            raise ValueError(f"нет фонем в словаре: {', '.join(sorted(set(phones.unknown)))}")
        if len(phones) > limit:
            for part in shorter(piece):
                pronounce(part)
            return
        base_ds = np.ones((1, len(phones)), dtype=np.float32)
        audio1, dur1, pros1 = run_once(phones, base_ds)
        frames1 = sum(dur1)
        if frames1 >= max_frames:
            for part in shorter(piece):
                pronounce(part)
            return
        if frames1 < 1 or audio1.shape != (1, frames1 * hop) or not np.isfinite(audio1).all():
            raise RuntimeError("ONNX returned invalid audio")
        if pros1 is not None and (pros1.ndim != 2 or pros1.shape != (frames1, 2)
                                  or not np.isfinite(pros1).all()):
            raise RuntimeError("ONNX returned invalid prosody")
        cur_audio, cur_dur, cur_pros, cur_ds = audio1, dur1, pros1, base_ds
        rms1 = _frame_rms(audio1[0], hop)
        thresh = _compute_sil_threshold(rms1, pros1)
        windows = _align_hyphen_windows(phones, candidates)
        targets = _detect_anomalies(phones, dur1, rms1, thresh, windows, speed)
        applied = {}
        if targets:
            cand_ds = base_ds.copy()
            for idx, scale in targets.items():
                cand_ds[0, idx] = np.float32(scale)
            try:
                audio2, dur2, pros2 = run_once(phones, cand_ds)
                if audio2.ndim == 2 and audio2.shape[0] == 1 and _accept_retry(
                        phones, dur1, audio1[0], rms1, dur2, audio2[0], pros2,
                        targets, windows, hop, speed, max_frames, thresh):
                    cur_audio, cur_dur, cur_pros, cur_ds = audio2, dur2, pros2, cand_ds
                    applied = targets
            except Exception:
                pass  # безопасный откат на валидный Pass 1
        if speech.guard_questions and question_kind(piece) == "yes_no" and cur_pros is not None:
            offset = correction(phones, cur_dur, cur_pros)
            if offset is not None:
                try:
                    audio_p, dur_p, pros_p = run_once(phones, cur_ds, offset)
                    frames_p = sum(dur_p)
                    if (1 <= frames_p < max_frames and audio_p.ndim == 2
                            and audio_p.shape == (1, frames_p * hop)
                            and np.isfinite(audio_p).all()):
                        if not applied:
                            cur_audio, cur_dur = audio_p, dur_p
                        elif _accept_retry(phones, dur1, audio1[0], rms1,
                                           dur_p, audio_p[0], pros_p,
                                           applied, windows, hop, speed, max_frames, thresh):
                            cur_audio, cur_dur = audio_p, dur_p
                except Exception:
                    pass
        final_frames = sum(cur_dur)
        if final_frames >= max_frames:
            return
        if final_frames < 1 or cur_audio.shape != (1, final_frames * hop) \
                or not np.isfinite(cur_audio).all():
            raise RuntimeError("ONNX returned invalid audio")
        output.append(cur_audio[0])

    for chunk in utterances(text):
        pronounce(chunk)
    if not output:
        raise NothingToPronounce("в тексте нет произносимых слов")
    wave = np.concatenate(output)
    peak = float(np.abs(wave).max())
    return wave * (0.99 / peak) if peak > 0.99 else wave
