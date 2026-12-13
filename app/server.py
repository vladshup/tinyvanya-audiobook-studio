"""Веб-интерфейс озвучивания аудиокниг на tiny-vanya / ONNX Runtime."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from book_parser import discover, parse_book
from config import (APP_VERSION, BOOKS_IN, BOOKS_OUT, DEFAULTS, ONNX_DIR,
                    ROOT, STATIC_DIR, VOICE_MODELS)
from job_manager import JobManager
from tts_client import available_providers, engine
import runtime_manager

app = FastAPI(title="Tiny Vanya Audiobook Studio")
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
manager = JobManager()
_uvicorn_server = None


class PreviewIn(BaseModel):
    input_dir: str
    demagog: bool = DEFAULTS["demagog"]


class JobIn(BaseModel):
    voice: str = DEFAULTS["voice"]
    device: str = DEFAULTS["device"]
    duration_guard: bool = DEFAULTS["duration_guard"]
    particle_to: bool = DEFAULTS["particle_to"]
    autofill_dict: bool = DEFAULTS["autofill_dict"]
    demagog: bool = DEFAULTS["demagog"]
    dialog_voices: bool = DEFAULTS["dialog_voices"]
    alternate_dialog: bool = DEFAULTS["alternate_dialog"]
    input_dir: str
    output_dir: str
    threads: int = DEFAULTS["threads"]
    speed: float = DEFAULTS["speed"]
    pitch_shift: float = DEFAULTS["pitch_shift"]
    pitch_range: float = DEFAULTS["pitch_range"]
    chunk_chars: int = DEFAULTS["chunk_chars"]
    mp3_mode: str = DEFAULTS["mp3_mode"]
    mp3_kbps: int = DEFAULTS["mp3_kbps"]
    mp3_vbr_q: int = DEFAULTS["mp3_vbr_q"]
    skip_existing: bool = DEFAULTS["skip_existing"]


def _voice_list() -> list[dict]:
    out = []
    for name, (onnx, meta) in VOICE_MODELS.items():
        out.append({
            "name": name,
            "available": onnx.is_file() and meta.is_file(),
            "path": str(onnx),
        })
    return out


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/version")
def version():
    return {"version": APP_VERSION}


@app.get("/api/defaults")
def defaults():
    d = dict(DEFAULTS)
    return {
        "input_dir": str(BOOKS_IN),
        "output_dir": str(BOOKS_OUT),
        "voices": _voice_list(),
        "defaults": d,
    }


@app.post("/api/pick")
def pick_folder(body: dict):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(title="Выберите папку")
        root.destroy()
        return {"path": path or ""}
    except Exception as e:
        return {"path": "", "error": str(e)}


@app.post("/api/preview")
def preview(body: PreviewIn):
    files = discover(Path(body.input_dir))
    out = []
    for f in files:
        try:
            # предпросмотру нужны только счётчики — Demagog здесь не нужен
            chapters = parse_book(f)
            out.append({"file": f.name, "chapters": len(chapters),
                        "chars": sum(len(c["text"]) for c in chapters),
                        "first": chapters[0]["title"] if chapters else ""})
        except Exception as e:
            out.append({"file": f.name, "error": str(e)})
    return {"files": out}


@app.get("/api/runtime")
def runtime_status():
    return runtime_manager.status()


@app.get("/api/engine")
def engine_status():
    providers = available_providers()
    cuda = "CUDAExecutionProvider" in providers
    return {
        "running": True,
        "mode": "ONNX Runtime",
        "voice": engine.loaded,
        "device": engine.device or "CPU",
        "duration_guard": engine.guard_active,
        "duration_guard_status": engine.guard_status,
        "cuda_available": cuda,
        "providers": providers,
        "sample_rate": engine.sample_rate,
        "models_dir": str(ONNX_DIR),
    }


@app.post("/api/start")
def start(body: JobIn):
    rt = runtime_manager.status()
    if rt["status"] in ("checking", "downloading"):
        return {"ok": False, "message": rt["message"] or "загрузка моделей ещё идёт"}
    if rt["status"] == "error":
        return {"ok": False, "message": f"runtime не готов: {rt['error']}"}
    voice = body.voice.upper()
    if voice not in VOICE_MODELS:
        return {"ok": False, "message": f"неизвестный голос: {body.voice}"}
    onnx, meta = VOICE_MODELS[voice]
    if not onnx.is_file() or not meta.is_file():
        return {"ok": False, "message": f"нет модели {onnx.name} в {ONNX_DIR}"}
    device = body.device.upper()
    if device not in ("CPU", "GPU"):
        return {"ok": False, "message": f"неизвестное устройство: {body.device}"}
    cfg = body.model_dump()
    cfg["voice"] = voice
    cfg["device"] = device
    ok, msg = manager.start(cfg)
    return {"ok": ok, "message": msg}


@app.get("/api/status")
def status():
    return manager.status()


@app.post("/api/cancel")
def cancel():
    manager.cancel()
    return {"ok": True}


@app.post("/api/shutdown")
def shutdown():
    import threading
    import time

    def _do_shutdown():
        time.sleep(0.5)
        if _uvicorn_server is not None:
            _uvicorn_server.should_exit = True

    threading.Thread(target=_do_shutdown, daemon=True).start()
    return {"ok": True}


if __name__ == "__main__":
    import io
    import sys
    import threading
    import time
    import traceback
    import webbrowser
    import uvicorn

    # в windowed-сборке pythonw не даёт консоль — uvicorn не должен писать в None
    if sys.stdout is None:
        sys.stdout = io.StringIO()
    if sys.stderr is None:
        sys.stderr = io.StringIO()

    try:
        def _open_browser():
            time.sleep(1.5)
            try:
                webbrowser.open("http://127.0.0.1:8765")
            except Exception:
                pass

        runtime_manager.ensure_local_readme()
        threading.Thread(target=_open_browser, daemon=True).start()
        runtime_manager.start_async()
        config = uvicorn.Config(app, host="127.0.0.1", port=8765,
                                log_config=None, access_log=False, log_level="critical")
        _uvicorn_server = uvicorn.Server(config)
        _uvicorn_server.run()
    except Exception:
        (ROOT / "tinyvanya_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
