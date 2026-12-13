"""Реплики с голосами: метки ♂/♀ из утилиты разметки или чередование.

Метки ставятся перед репликой; Demagog-RS их не трогает, но склеивает пустые
строки, поэтому искать метку надо в любом месте потока, а не только в начале
строки.
"""
import re

MALE, FEMALE = "♂", "♀"
_DIALOG = re.compile(r"^\s*(?:[—–-]|«|[„\"'])")


def _split_long(line: str, limit: int) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", line) if s.strip()]
    out, cur = [], ""
    for sentence in sentences:
        while len(sentence) > limit:
            if cur:
                out.append(cur)
                cur = ""
            out.append(sentence[:limit])
            sentence = sentence[limit:]
        if cur and len(cur) + len(sentence) + 1 > limit:
            out.append(cur)
            cur = ""
        cur = (cur + " " + sentence).strip()
    if cur:
        out.append(cur)
    return out or [line]


def split_voiced(text: str, limit: int, base_voice: str, *,
                 alternate: bool = False) -> list[tuple[str, str]]:
    """Вернуть куски `(голос, текст)`; метки ♂/♀ важнее чередования."""
    limit = max(200, int(limit))
    other = "F1" if base_voice == "M1" else "M1"
    segments: list[tuple[str | None, str]] = []
    # разрезаем по символу метки до разбиения на предложения: после Demagog
    # пустые строки исчезают и метка может оказаться в середине потока
    for piece in re.split(r"(?=[♂♀])", text.strip()):
        mark = None
        if piece[:1] in (MALE, FEMALE):
            mark = "M1" if piece[0] == MALE else "F1"
            piece = piece[1:].strip()
        for para in re.split(r"\n\s*\n", piece):
            for raw in para.splitlines():
                line = raw.strip()
                if line:
                    for part in _split_long(line, limit):
                        segments.append((mark, part))

    parts: list[tuple[str, str]] = []
    cur_voice, cur = base_voice, ""
    next_voice = base_voice
    for mark, line in segments:
        if mark is not None:
            voice = mark
        elif alternate and _DIALOG.match(line):
            voice = next_voice
            next_voice = other if next_voice == base_voice else base_voice
        else:
            voice = base_voice
            if alternate:
                next_voice = base_voice
        if cur and (voice != cur_voice or len(cur) + len(line) + 2 > limit):
            parts.append((cur_voice, cur))
            cur = ""
        cur = (cur + "\n\n" + line) if cur else line
        cur_voice = voice
    if cur:
        parts.append((cur_voice, cur))
    return parts or [(base_voice, text.strip())]
