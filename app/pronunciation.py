"""Внешний словарь произношения и нормализация ударений (по Tiny-Vanya-GUI 0.2).

Готовые фонемы для слова возвращаются прямо из `_v2_compound`: фронтенд не
разбирает дефис на отдельные word spans и не вставляет токены пауз (<sp>).
"""
import json
import re
import threading
from pathlib import Path

from config import ONNX_DIR, ROOT

DICT_PATH = ROOT / "dic.txt"
SEPARATOR = "_"
_STRESS_VOWELS = "аеёиоуыэюя"
_STRESS_SUFFIXES = frozenset(("то", "нибудь", "либо"))
_STRESS_WORD = re.compile(r"(?:\+?[а-яёa-z](?:\u0301)?)+(?:-(?:\+?[а-яёa-z](?:\u0301)?)+)*", re.I)
_QUOTED = re.compile(r"'([^']+)'")

# Фонемы взяты из frontend модели v0.4.12 (проверяются при загрузке словаря).
# У безударной частицы -то даём редуцированный гласный ə — так естественнее.
DEFAULT_DICTIONARY = """# Внешний словарь произношения tiny-vanya (строение как в Tiny-Vanya-GUI 0.2).
# Формат: слово <TAB или пробелы> фонемы через '_', ударение ˈ/ˌ перед гласной.
# Файл создаётся один раз и не перезаписывается — добавьте свои слова ниже.
что-то\tʃ_t_ˈo_t_ə
кто-то\tk_t_ˈo_t_ə
какое-то\tk_a_k_ˈo_j_i_t_ə
как+ое-то\tk_a_k_ˈo_j_i_t_ə
кое-то\tk_a_k_ˈo_j_i_t_ə
ко+е-то\tk_a_k_ˈo_j_i_t_ə
кое-либо\tk_a_k_ˈo_j_ɭʲ_i_b_ʌ
ко+е-либо\tk_a_k_ˈo_j_ɭʲ_i_b_ʌ
какой-либо\tk_a_k_ˈo_j_ɭʲ_i_b_ʌ
чём-нибудь\ttʃʲ_ˈɵ_m_nʲ_i_b_u_tʲ
чём-ниб+удь\ttʃʲ_ˈɵ_m_nʲ_i_b_u_tʲ
рыцарь-телохранитель\tr_ˈy_ts_ʌ_r_ɪ^_tʲ_i_ɭ_ʌ_x_r_a_nʲ_ˈi_tʲ_i_ɭʲ
р+ыцарь-телохран+итель\tr_ˈy_ts_ʌ_r_ɪ^_tʲ_i_ɭ_ʌ_x_r_a_nʲ_ˈi_tʲ_i_ɭʲ
из-за\tɪ_s_z_ɑ
из-з+а\tɪ_s_z_ɑ
кое-что\tk_o_j_ɪ_ʃ_t_ˈo
кое-какой\tk_o_j_ɪ_k_a_k_ˈo_j
кое-как\tk_o_j_ɪ_k_ˈɑ_k
кое-куда\tk_o_j_ɪ_k_u_d_ˈɑ
кое-где\tk_o_j_ɪ_ɡ_dʲ_ˈe
кое-когда\tk_o_j_ɪ_k_ʌ_ɡ_d_ˈɑ
кое-чем\tk_o_j_ɪ_tʃʲ_ˈe_m
кое-кому\tk_o_j_ɪ_k_ʌ_m_ˈu
как-то\tk_ˈɑ_k_t_ə
где-то\tɡ_dʲ_ˈe_t_ə
когда-то\tk_ʌ_ɡ_d_ˈɑ_t_ə
какой-то\tk_a_k_ˈo_j_t_ə
какая-то\tk_a_k_ˈɑ_ja_t_ə
том+а\tt_ə_m_ˈɑ
"""

_lock = threading.Lock()
_DICT_LOCAL = threading.local()
_installed = False
_snapshot: dict[str, str] = {}
_PARTICLE_TO = False


def set_particle_to(enabled: bool):
    """Включить/выключить коррекцию безударной частицы -то (TV-10)."""
    global _PARTICLE_TO
    _PARTICLE_TO = bool(enabled)


def start_guard_collection():
    """Собирать события слов для Duration Guard в текущем потоке (как TV-23)."""
    _DICT_LOCAL.guard_words = []
    _DICT_LOCAL.collect_guard = True


def finish_guard_collection() -> list[dict]:
    events = list(getattr(_DICT_LOCAL, "guard_words", ()) or ())
    _DICT_LOCAL.guard_words = []
    _DICT_LOCAL.collect_guard = False
    return events


def _raw_to_expected_phones(frontend, spelling: str, raw: str):
    """raw-строку фонем развернуть в (symbols, stress) так же, как `_phonemize_v2`."""
    soft_nl = getattr(frontend, "_soft_nl", None)
    if callable(soft_nl):
        raw = soft_nl(spelling, raw)
    speakable_map = getattr(frontend, "_SPEAKABLE", {})
    speakable_fn = getattr(frontend, "_speakable", None)
    vowel_set = frontend.VOWEL_SET
    symbols, stress = [], []
    for raw_word in raw.split():
        if symbols:
            symbols.append(frontend.SP)
            stress.append(0)
        for phone, mapped, carrier, level in frontend.word_phones(raw_word):
            if mapped is None and phone in speakable_map:
                replacement = speakable_map[phone]
                mapped = replacement
                carrier = next((i for i, p in enumerate(replacement) if p in vowel_set), 0)
            if mapped is None:
                mapped = (frontend.UNK,)
            elif callable(speakable_fn):
                mapped, carrier = speakable_fn(mapped, carrier)
            symbols.extend(mapped)
            stress.extend(level if i == carrier else 0 for i in range(len(mapped)))
    return tuple(symbols), tuple(stress)


def ensure_dictionary() -> Path:
    """Создать dic.txt рядом с exe (при первом запуске), не перезаписывая пользовательский."""
    try:
        if not DICT_PATH.exists():
            DICT_PATH.write_text(DEFAULT_DICTIONARY, encoding="utf-8")
    except Exception:
        pass
    return DICT_PATH


def _stress_parse(part: str):
    spelling, marks, vowel_index, before = [], [], 0, False
    for char in part.lower():
        if char == "+":
            if before:
                return None
            before = True
        elif char == "\u0301":
            if before or not spelling or spelling[-1] not in _STRESS_VOWELS:
                return None
            marks.append(vowel_index)
        else:
            if before and char not in _STRESS_VOWELS:
                return None
            spelling.append(char)
            if char in _STRESS_VOWELS:
                vowel_index += 1
                if before:
                    marks.append(vowel_index)
            before = False
    if before or len(marks) != len(set(marks)):
        return None
    return "".join(spelling), marks


def _strip_marks(part: str) -> str:
    return part.replace("+", "").replace("\u0301", "")


def _dict_key_parts(word: str | None) -> tuple[str | None, str | None]:
    if word is None:
        return None, None
    if not word:
        return "", ""
    low = word.lower()
    if "+" not in low and "\u0301" not in low:
        return low, low
    exact, unmarked = [], []
    for part in low.split("-"):
        parsed = _stress_parse(part)
        if parsed is None:
            return None, None
        spelling, marks = parsed
        marked = []
        vowel_index = 0
        for char in spelling:
            if char in _STRESS_VOWELS:
                vowel_index += 1
                if vowel_index in marks:
                    marked.append("+")
            marked.append(char)
        exact.append("".join(marked))
        unmarked.append(spelling)
    return "-".join(exact), "-".join(unmarked)


def _dict_lookup(snapshot: dict[str, str], word: str | None) -> str | None:
    exact, unmarked = _dict_key_parts(word)
    if exact is None:
        return None
    hit = snapshot.get(exact)
    if hit is not None:
        return hit
    if unmarked != exact:
        return snapshot.get(unmarked)
    return None


def load_dictionary(path: Path | None = None) -> dict[str, str]:
    """Прочитать словарь; некорректная строка не роняет приложение — пропускается."""
    path = path or DICT_PATH
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError):
        return {}
    from tiny_vanya import text as frontend

    out: dict[str, str] = {}
    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        key, _unmarked = _dict_key_parts(parts[0])
        transcription = parts[1].strip()
        if not key or not transcription:
            continue
        units = [u.lstrip("ˈˌ") for u in transcription.split(SEPARATOR)]
        if any(u not in frontend.PHONE_SET for u in units):
            continue
        out[key] = transcription
    return out


def normalize_chunk_stress(text: str, snapshot: dict[str, str] | None = None) -> str:
    """Снять ударения с частиц/приставки; дефисные слова с двумя ударениями читать по частям.

    Слова из словаря не изменяются — их транскрипция уже задана в dic.txt.
    """
    snapshot = snapshot if snapshot is not None else _snapshot
    if "-" not in text or ("+" not in text and "\u0301" not in text):
        return text

    def fix(match):
        word = match.group()
        if _dict_lookup(snapshot, word) is not None:
            return word
        parts = word.split("-")
        parsed = [_stress_parse(part) for part in parts]
        if any(item is None for item in parsed):
            return word
        spellings = [item[0] for item in parsed]
        if len(parts) == 2 and spellings == ["из", "за"]:
            return "-".join(_strip_marks(part) for part in parts)
        suffix = spellings[-1] if len(parts) > 1 and spellings[-1] in _STRESS_SUFFIXES else None
        prefix = len(parts) > 1 and spellings[0] == "кое"
        if not suffix and not prefix:
            total = sum(len(item[1]) for item in parsed)
            if total > 1 and all(len(item[1]) <= 1 for item in parsed):
                # GUI 0.2 ставит здесь пробел (два word spans => пауза между
                # частями). Мы сохраняем дефис и только одно ударение — в первой
                # размеченной части; остальные метки снимаем. Так пользователь
                # не теряет выбранное ударение, а модель не падает на
                # «несколько основных ударений».
                keep = next((i for i, item in enumerate(parsed) if item[1]), 0)
                fixed = [part if i == keep else _strip_marks(part)
                         for i, part in enumerate(parts)]
                return "-".join(fixed)
            return word
        start, end = int(prefix), len(parts) - int(bool(suffix))
        if end - start != 1:
            return word
        fixed = list(parts)
        if prefix:
            fixed[0] = _strip_marks(parts[0])
        if suffix:
            fixed[-1] = _strip_marks(parts[-1])
        return "-".join(fixed)

    return _STRESS_WORD.sub(fix, text)


def install(snapshot: dict[str, str] | None = None) -> bool:
    """Один раз за процесс подменить `_v2_compound` на версию со словарём."""
    global _installed, _snapshot
    with _lock:
        if snapshot is not None:
            _snapshot = snapshot
        if _installed:
            return True
        try:
            from tiny_vanya import text as frontend

            original = frontend._v2_compound
        except (ImportError, AttributeError):
            return False
        if getattr(original, "_tv_dict_wrapper", False):
            _installed = True
            return True

        def _record_guard_word(word, result, raw_for):
            """Событие слова для точного выравнивания дефисных стыков (TV-23)."""
            if not getattr(_DICT_LOCAL, "collect_guard", False):
                return
            events = getattr(_DICT_LOCAL, "guard_words", None)
            if events is None:
                events = []
                _DICT_LOCAL.guard_words = events

            def opaque():
                events.append({"word": word, "is_hyphen": False, "opaque": True})

            if not isinstance(result, str) or not result.split():
                opaque()
                return
            from tiny_vanya import text as frontend
            parts = word.split("-")
            is_hyphen = len(result.split()) == 1 and "-" in word and len(parts) >= 2
            try:
                if is_hyphen:
                    spellings = []
                    for part in parts:
                        parsed = _stress_parse(part)
                        spellings.append(part if parsed is None else parsed[0])
                    whole_spelling = "-".join(spellings)
                else:
                    parsed = _stress_parse(word)
                    whole_spelling = word if parsed is None else parsed[0]
                    spellings = None
                syms, stress = _raw_to_expected_phones(frontend, whole_spelling, result)
                part_syms = None
                if is_hyphen and spellings:
                    collected = []
                    for sp_part in spellings:
                        part_raw = raw_for(sp_part)
                        if not isinstance(part_raw, str) or not part_raw or " " in part_raw:
                            collected = None
                            break
                        p_syms = _raw_to_expected_phones(frontend, sp_part, part_raw)[0]
                        if not p_syms:
                            collected = None
                            break
                        collected.append(p_syms)
                    part_syms = tuple(collected) if collected is not None else None
            except Exception:  # fail-open: сохраняем позицию как opaque
                opaque()
                return
            events.append({"word": word, "is_hyphen": is_hyphen, "syms": syms,
                           "stress": stress, "part_syms": part_syms, "opaque": False})

        def _v2_compound(word, raw, pronunciations, raw_for, *, corpus_labels):
            if not corpus_labels:
                hit = _dict_lookup(_snapshot, word)
                if hit is not None:
                    _record_guard_word(word, hit, raw_for)
                    return hit
            result = original(word, raw, pronunciations, raw_for, corpus_labels=corpus_labels)
            if not corpus_labels and isinstance(result, str):
                last = word.split("-")[-1].replace("+", "").replace("\u0301", "")
                if _PARTICLE_TO and last == "то" and result.endswith("t_ʌ"):
                    result = result[:-len("t_ʌ")] + "t_ə"
            _record_guard_word(word, result, raw_for)
            return result

        _v2_compound._tv_dict_wrapper = True
        _v2_compound._tv_dict_original = original
        frontend._v2_compound = _v2_compound
        _installed = True
        return True


def extract_candidates(text: str) -> set[str]:
    """Слова с постфиксом, двойным ударением или приставкой кое-, которых нет в словаре."""
    found: set[str] = set()
    for match in _STRESS_WORD.finditer(text):
        word = match.group()
        if "-" not in word:
            continue
        parts = word.split("-")
        bare = [_strip_marks(part) for part in parts]
        marks = sum(len(item[1]) for item in (_stress_parse(p) for p in parts) if item)
        if (bare[-1] in _STRESS_SUFFIXES or marks > 1 or bare[0] == "кое"
                or "+" in word or "\u0301" in word):
            found.add(word)
    return found


def _transcription_units(phonemized) -> str:
    from tiny_vanya import text as frontend

    service = {frontend.PAD, frontend.BOS, frontend.EOS, frontend.SP}
    punctuation = set(frontend.PUNCTUATION)
    units = []
    for symbol, level in zip(phonemized.symbols, phonemized.stress):
        if symbol in service or symbol in punctuation:
            continue
        units.append(("ˈ" if level == 1 else "ˌ" if level == 2 else "") + symbol)
    return SEPARATOR.join(units)


def _generate_transcription(word: str, snapshot: dict[str, str],
                            pronunciations, frontend_name: str) -> str | None:
    from tiny_vanya import text as frontend

    candidate = normalize_chunk_stress(word, snapshot)
    variants = []
    if candidate != word:
        variants.append(candidate)
    base = candidate.replace("+", "").replace("\u0301", "")
    if base not in variants:
        variants.append(base)
    for variant in list(variants):
        if "кое-" in variant:
            alternative = variant.replace("кое-", "какое-")
            if alternative not in variants:
                variants.append(alternative)
    seen = set()
    for variant in variants:
        if variant in seen:
            continue
        seen.add(variant)
        try:
            phones = frontend.phonemize(variant, pronunciations=pronunciations,
                                        frontend_name=frontend_name)
        except Exception:
            continue
        units = _transcription_units(phones)
        if not units:
            continue
        if _strip_marks(word.split("-")[-1]) == "то" and units.endswith("t_ʌ"):
            units = units[:-len("t_ʌ")] + "t_ə"
        return units
    return None


def autofill_dictionary(words: set[str]) -> int:
    """Добавить отсутствующие слова в dic.txt и в текущий снимок словаря."""
    global _snapshot
    ensure_dictionary()
    from tiny_vanya import text as frontend  # noqa: F401 — проверка зависимостей

    try:
        config = json.loads((ONNX_DIR / "m1.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    pronunciations = config.get("pronunciations")
    frontend_name = config.get("frontend", "espeak-ru-dialogs-v2")

    with _lock:
        snapshot = dict(_snapshot) if _snapshot else load_dictionary(DICT_PATH)
        new: dict[str, str] = {}
        for word in sorted(words):
            if _dict_lookup(snapshot, word) is not None:
                continue
            transcription = _generate_transcription(word, snapshot, pronunciations, frontend_name)
            if not transcription:
                continue
            key = _dict_key_parts(word)[0]
            if not key or key in snapshot or key in new:
                continue
            new[key] = transcription
        if new:
            snapshot.update(new)
            try:
                with open(DICT_PATH, "a", encoding="utf-8") as f:
                    f.write("\n# автоматически добавлено перед озвучиванием\n")
                    for word in sorted(words):
                        key = _dict_key_parts(word)[0]
                        if key in new:
                            f.write(f"{word}\t{new[key]}\n")
            except OSError:
                pass
        _snapshot = snapshot
    if new:
        install(snapshot)
    return len(new)
