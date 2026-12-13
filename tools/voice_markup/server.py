"""Отдельная утилита разметки реплик по голосам M1/F1 через локальный LLM.

Запуск: python tools/voice_markup/server.py  (открывает http://127.0.0.1:8766)
Результат — текст с метками ♂/♀ в начале реплики; их понимает основная программа.
"""
import json
import re
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PORT = 8766
STATIC = Path(__file__).resolve().parent / "static"

SYSTEM_PROMPT = """Ты редактор аудиокниги для двух голосов: M1 (мужской) и F1 (женский).
Разбей текст на реплики и для каждой укажи голос. Не переписывай, не сокращай и не исправляй текст:
поля text дословно повторяют входной текст, а их конкатенация равна входному тексту.
Сохраняй пунктуацию и порядок абзацев. Реплики或无marked повествования тоже должны быть в массиве.

Ответь только компактным JSON-массивом без пояснений:
[{"voice":"M1|F1","name":"Имя или пусто","text":"дословный фрагмент","mark":""}]
Поле mark — короткая ремарка ([шёпотом], [вздыхает]) или пусто. В текст её не включай."""

USER_PROMPT = """Известные персонажи (имя -> голос): {known}

Разбей текст на фрагменты по репликам. Для известных имён сохрани тот же голос.
ТЕКСТ:
<<<
{text}
>>>"""


class MarkIn(BaseModel):
    text: str
    endpoint: str = "http://127.0.0.1:8080/v1/chat/completions"
    model: str = "gemma-4-31b"
    chunk_chars: int = 10000
    temperature: float = 0.2
    timeout: int = 600


app = FastAPI(title="Voice markup")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


def _ws_index(text: str) -> tuple[str, list[int]]:
    chars, idx = [], []
    for i, ch in enumerate(text):
        if not ch.isspace():
            chars.append(ch)
            idx.append(i)
    return "".join(chars), idx


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _units(text: str, max_chars: int):
    for para in re.split(r"\n{2,}", text.strip()):
        if not para.strip():
            continue
        if len(para) <= max_chars:
            yield para
            continue
        buf = ""
        for sentence in re.split(r"(?<=[.!?…])\s+", para):
            while len(sentence) > max_chars:
                yield sentence[:max_chars]
                sentence = sentence[max_chars:]
            if buf and len(buf) + 1 + len(sentence) > max_chars:
                yield buf
                buf = ""
            buf = (buf + " " + sentence).strip()
        if buf:
            yield buf


def _chunks(text: str, max_chars: int) -> list[str]:
    out, cur = [], ""
    max_chars = max(1000, int(max_chars))
    for unit in _units(text, max_chars):
        if cur and len(cur) + 2 + len(unit) > max_chars:
            out.append(cur + "\n\n")
            cur = unit
        else:
            cur = cur + "\n\n" + unit if cur else unit
    if cur:
        out.append(cur + "\n\n")
    return out


def _extract_json(content: str) -> list | None:
    content = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content.strip()).strip()
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("["), content.rfind("]")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(content[start : end + 1])
        except json.JSONDecodeError:
            return None
    return obj if isinstance(obj, list) else None


def _call_llm(prompt: str, cfg: MarkIn) -> tuple[list | None, str]:
    body = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": cfg.temperature,
        "reasoning_effort": "none",
    }
    payload = json.dumps(body).encode("utf-8")
    last = ""
    for attempt in range(2):
        try:
            request = urllib.request.Request(
                cfg.endpoint, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=cfg.timeout) as response:
                data = json.load(response)
            parsed = _extract_json(data["choices"][0]["message"]["content"])
            if parsed is not None:
                return parsed, ""
            last = "LLM вернул не JSON"
        except Exception as exc:
            last = str(exc)
    return None, last


def _apply(original: str, segments: list, known: dict[str, str]) -> str:
    compact, idx = _ws_index(original)
    out, cursor = [], 0
    for seg in segments:
        if not isinstance(seg, dict):
            raise ValueError("некорректный сегмент")
        frag = _norm(seg.get("text"))
        if not frag:
            continue
        pos = compact.find(frag, cursor)
        if pos < 0:
            raise ValueError("LLM изменил текст — фрагмент пропущен")
        start, end = idx[pos], idx[pos + len(frag) - 1] + 1
        # ремарки [ ... ] в озвучке tiny-vanya не нужны — выбрасываем
        piece = re.sub(r"\[[^\]]*\]", "", original[start:end]).strip()
        if piece:
            voice = str(seg.get("voice") or "").strip().upper()
            name = str(seg.get("name") or "").strip()
            if name and voice in ("M1", "F1"):
                known[name] = voice
            out.append(("♂ " if voice == "M1" else "♀ " if voice == "F1" else "") + piece)
        cursor = pos + len(frag)
    if cursor < len(compact):
        out.append(original[idx[cursor - 1] + 1:].strip())
    return "\n\n".join(p for p in out if p)


@app.post("/api/mark")
def mark(body: MarkIn):
    text = body.text.strip()
    if not text:
        return {"error": "введите текст"}
    known: dict[str, str] = {}
    pieces, log = [], []
    for number, chunk in enumerate(_chunks(text, body.chunk_chars), 1):
        names = "; ".join(f"{n} -> {v}" for n, v in known.items()) or "нет"
        segments, error = _call_llm(USER_PROMPT.format(known=names, text=chunk), body)
        if segments is None:
            log.append(f"фрагмент {number}: {error} — оставлен без меток")
            pieces.append(chunk)
            continue
        try:
            pieces.append(_apply(chunk, segments, known))
            log.append(f"фрагмент {number}: размечен")
        except ValueError as exc:
            log.append(f"фрагмент {number}: {exc}")
            pieces.append(chunk)
    return {"text": "\n\n".join(pieces), "log": log, "known": known}


if __name__ == "__main__":
    STATIC.mkdir(parents=True, exist_ok=True)
    threading = __import__("threading")
    threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}/")).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT)
