"""Подбор строки для dic.txt: python tools/word_transcription.py "том+а".

Печатает фонемы в формате модели. Прослушайте результат и добавьте строку
в dic.txt рядом с exe (или в корень проекта при запуске из исходников).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from config import ONNX_DIR
from pronunciation import install, load_dictionary, normalize_chunk_stress


def units_of(phonemized) -> str:
    from tiny_vanya import text as frontend

    service = {frontend.PAD, frontend.BOS, frontend.EOS, frontend.SP}
    punctuation = set(frontend.PUNCTUATION)
    out = []
    for symbol, level in zip(phonemized.symbols, phonemized.stress):
        if symbol in service or symbol in punctuation:
            continue
        out.append(("ˈ" if level == 1 else "ˌ" if level == 2 else "") + symbol)
    return "_".join(out)


def main():
    if len(sys.argv) < 2:
        print('Использование: python tools/word_transcription.py "слово+с-ударением"')
        return 1
    word = sys.argv[1].strip()
    snapshot = load_dictionary()
    install(snapshot)

    from tiny_vanya import text as frontend

    config = json.loads((ONNX_DIR / "m1.json").read_text(encoding="utf-8"))
    pronunciations = config.get("pronunciations")
    frontend_name = config.get("frontend", "espeak-ru-dialogs-v2")

    candidate = normalize_chunk_stress(word, snapshot)
    errors = []
    for attempt in (candidate, candidate.replace("+", ""),
                    candidate.replace("кое-", "какое-"), candidate.replace("кое-", "какое-").replace("+", "")):
        try:
            phones = frontend.phonemize(attempt, pronunciations=pronunciations,
                                        frontend_name=frontend_name)
            print(f"{word}\t{units_of(phones)}")
            print(f"#    получено из: {attempt}")
            return 0
        except Exception as exc:  # UnsupportedAccent и др.
            errors.append(f"{attempt}: {exc}")
    print("Не удалось получить фонемы. Попробуйте ручную правку слова.")
    for line in errors:
        print("  " + line)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
