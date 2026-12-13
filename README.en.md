# Tiny Vanya Audiobook Studio

[Русский](README.md) · **English**

A local Windows app that narrates audiobooks with [region23/tiny-vanya](https://huggingface.co/region23/tiny-vanya) using ONNX Runtime on the CPU. Input: `.txt`, `.fb2`, `.fb2.zip`; output: one MP3 per chapter. Your text never leaves the machine, and no GPU is needed.

## Features

- Batch processing of a folder of books (recursive).
- Chapter splitting (fb2 sections, «Chapter N» / «Глава N» markers), otherwise chunks of 50 KB.
- Each chapter is additionally split into paragraph/sentence chunks (~900 chars) for progress and ETA only. Output is still **one MP3 per chapter**.
- Two fixed voices: `M1` (male) and `F1` (female). No voice cloning in this model.
- **CPU / GPU (CUDA)** switch. GPU mode enables `cudnn_conv1d_pad_to_nc1d=1`: without it ONNX Runtime sends 23 one-dimensional convolutions through cuDNN's generic 2D path and is slower than CPU; with it CUDA is many times faster. If CUDA/cuDNN are unavailable, the app falls back to CPU automatically.
- Speed, pitch shift and pitch range controls; configurable CPU thread count.
- MP3 CBR 64–192 kbps or VBR LAME.
- Book preview, ETA, RTF, browser-saved settings; a proper Exit button.
- RU/EN interface switch in the top-right corner; Russian by default.

## Requirements

| Component | Minimum | Recommended |
|---|---|---|
| OS | Windows 10 64-bit | Windows 11 64-bit |
| GPU | none | NVIDIA with a CUDA 13+ driver for GPU mode (driver 580+) |
| RAM | 8 GB | 16 GB |
| Disk | ~1.5–2 GB free (exe + models + FFmpeg + MP3 output) | SSD |
| Network | only on first launch (models + FFmpeg download) | — |

The model has 36M parameters, 150 MB per voice, 24 kHz mono, and runs many times faster than real time on 4 CPU threads.

## Quick start (Windows)

1. Build the exe (below) or grab a release build.
2. On first launch the app **downloads the models** (`m1.onnx`/`m1.json`, `f1.onnx`/`f1.json`, 150 MB each) and FFmpeg into `models\onnx\` and `runtime\ffmpeg\`. Progress is shown in the top-right corner; Start stays disabled until it finishes.
3. Put your books (`.txt`, `.fb2`, `.fb2.zip`) into `books_in\` next to the exe.
4. Open `http://127.0.0.1:8765` (usually opens automatically), choose input/output folders and a voice, then press Start.
5. MP3s appear in `books_out\`, one subfolder per book and one file per chapter.

> Advanced users can download the models manually with `tools\fetch_models.ps1` (with SHA256 verification).

## Build from source

Python **3.11–3.14** is required (3.15 is not supported by the package) plus Git — one dependency (`dizione`) is installed from GitHub. `onnxruntime-gpu[cuda,cudnn]` pulls CUDA 13 and cuDNN 9 as `nvidia-*` pip packages; no separate CUDA toolkit install is needed.

```bat
python -m pip install -r requirements.txt
build.bat
```

`build.bat` produces `dist\TinyVanyaAudiobook.exe` with PyInstaller and embeds the UI.

Run without building:

```bat
set TINYVANYA_HOME=C:\path\to\data
python app\server.py
```

Environment variables:

| Variable | Meaning |
|---|---|
| `TINYVANYA_HOME` | where `models/`, `books_in/`, `books_out/` live (defaults to the project/exe folder) |
| `TINYVANYA_RUNTIME` | where `ffmpeg/ffmpeg.exe` lives (defaults to `<HOME>/runtime`) |
| `TINYVANYA_FFMPEG` | use system FFmpeg from PATH (disables auto-download) |

## Defaults and why

| Setting | Value | Why |
|---|---|---|
| Voice | `M1` | the model's default male voice |
| Device | `CPU` | works everywhere; GPU is opt-in and falls back to CPU if CUDA is missing |
| Duration Guard | on | removes abnormal pauses in hyphenated words without changing phonemes |
| `-то` correction | off | replaces unstressed `t_ʌ` with `t_ə`; `dic.txt` entries take priority |
| `dic.txt` auto-fill | on | appends unknown hyphenated words to the dictionary before narration; can be turned off |
| Demagog-RS preprocessing | on | numbers and dates as words, ё-ification, homographs, stress; can be turned off |
| Two-voice dialogues | on | `♂` (M1) and `♀` (F1) at the start of a line; unmarked text uses the selected voice |
| Alternate unmarked replies | off | quoted / dash replies alternate voices when no markers are present |
| Voice model mode | one model | `voice=M1/F1` fed to one session; «two models» is for timbre comparison |
| Speed | 1.0 | the trained tempo; judged more natural by listening |
| Pitch shift | 0.000 | the model's native pitch; judged more natural by listening |
| Pitch range | 1.0 | as predicted; 0 is a flat tone |
| CPU threads | 4 | a compromise for a typical laptop |
| Chunk | 900 chars | the model splits long sentences itself; chunks only give useful progress |
| MP3 | 128 kbps CBR | changeable in the UI (64–192 or VBR) |

## Fixing the reading

Plain text usually needs no markup, but the model understands a few hints:

- **Stress:** `+` before the stressed vowel — `z+amok` vs. `zam+ok`. For 312 common homographs the model picks stress from context.
- **Yo (ё):** restored automatically in ~84,000 words; where both spellings are real words (`все/всё`), write ё yourself.
- **Intonation:** follows punctuation; `?` is a question, `!` an exclamation, `,` `—` `:` `…` add pauses.
- **Question focus:** `^` before the word being asked about: `Ты купил ^хлеб?`.
- **English:** with Demagog-RS preprocessing on, Latin text is transliterated (`Gold` → `голд`, `GUI` → `гаи`); turn preprocessing off to keep Latin as written. Without it, acronyms inside Russian sentences get Russian letter names (`API` → «эй пи ай»).
- If the model rejects an explicit stress mark (e.g. on the particle `чём-ниб+удь` or a word with two `+`), the app drops just that mark, retries the chunk and writes a warning to the log — the whole book is not aborted. The words `кое-то` / `кое-либо` (including stressed forms like `ко+е-то`) are unknown to the model and are automatically read as `какое-то` / `какое-либо`.
- Pauses inside compound words (`что-то`, `какое-то`, `рыцарь-телохранитель`) come from the weights themselves, not from markup. They can be tuned in `dic.txt` or suppressed by the **Duration Guard** (on by default) — see below.

## Hyphen pauses and the `dic.txt` dictionary

`dic.txt` (next to the exe, or in the project root) holds ready-made phoneme sequences for individual words. For a word found there the app returns the phonemes directly, without letting the frontend split the hyphen, so you can tune the pronunciation and remove an unwanted pause.

Line format: `word<TAB>phonemes_separated_by_underscores`; stress marks `ˈ` / `ˌ` go before a vowel. Generate a hint with:

```bat
python tools\word_transcription.py "том+а"
```

The file is created once and is never overwritten; restart the app after editing. Words with invalid stress marks in the key simply don't match — the default behaviour is kept.

Before every job the app **automatically appends** words with the postfixes `-то/-либо/-нибудь`, double hyphenated words and `кое-` words that are not in the dictionary yet; phonemes come from the model's frontend and the entries are marked with `# автоматически добавлено перед озвучиванием`. If a result sounds bad, delete the line from `dic.txt` and restart the app.

## Demagog-RS preprocessing

Enabled by default. Before chunking, the text goes through the [Demagog-RS](https://github.com/neverbusher/Demagog-RS) 0.1.16 CPU CLI with the full set of 33 dictionaries (numbers and dates as words, ё-ification, homographs, contextual stress, names, toponyms, hard «э» and Latin transliteration). The 27 MB archive with the dictionaries is bundled into the exe and unpacked into `%LOCALAPPDATA%\TinyVanya\demagog-rs\` on first use; no internet is needed. Building from source without `vendor\demagog-rs\` downloads the archive from GitHub once. If the CLI is unavailable, narration continues with the original text and a warning in the log.

Number/date service tags (`<двадцать пять::form>`) are stripped before synthesis — only the stressed word reaches the audio. Demagog-RS code is MIT; the bundled dictionaries belong to their authors (see `THIRD_PARTY_NOTICES.md`, unpacked alongside it).

## Two-voice dialogues

tiny-vanya has both M1 and F1 — the `voice` input of the ONNX graph, no retraining needed. Put `♂` (male) or `♀` (female) at the start of a reply; the app strips the marker and renders that chunk with the matching voice. Demagog-RS leaves these symbols intact. Without markers everything uses the selected voice; with «Alternate unmarked replies» on, quoted and dash-prefixed replies switch between M1/F1 (a rough fallback).

By default only **one** ONNX session is loaded and the voice changes per input — no extra 150 MB and no second Duration Guard cache. The «two models» mode (`m1.onnx` / `f1.onnx`) gives a slightly different F1 timbre but needs two sessions; it is kept for listening comparison.

Replies are marked by a separate utility, [tools/voice_markup](tools/voice_markup/README.md), with its own HTML GUI: it calls a local llama.cpp server, returns text with `♂`/`♀` markers and verifies that the text was not rewritten. It is not bundled into the exe and is optional.

## Duration Guard

Enabled by default (the "Pauses" section in the UI). Before the first session the app patches a **copy** of the ONNX graph into `runtime\onnx_duration_cache\`, adding a `duration_scale` input; the original models are untouched. After the first pass it looks for abnormally long low-RMS stretches inside hyphenated words and retries with shortened durations. The second pass is accepted only if it actually reduces the pause without worsening neighbouring words. If patching is unavailable, the app silently falls back to normal synthesis.

A separate switch enables correction of the unstressed `-то` particle (`t_ʌ` → `t_ə`); it is off by default. Phonemes from `dic.txt` take priority over both corrections.

## Quality notes

- Tiny Vanya has no voice cloning — only the two fixed voices.
- Intonation may jump slightly at chunk borders: that's the trade-off for fine-grained progress.
- Rare words outside the dictionaries may get the wrong stress; fix them with `+`.
- Questions rise less at the end than in natural speech; `^` helps.
- On an RTX 3060, GPU mode with `cudnn_conv1d_pad_to_nc1d=1` is an order of magnitude faster than CPU (RTF ~200 vs ~5 reported in the 4PDA thread); without that flag GPU is slower than CPU.

## Structure

```
app/                     FastAPI backend + UI
  server.py              HTTP API, defaults, uvicorn entry point
  runtime_manager.py     ONNX model and FFmpeg auto-download
  job_manager.py         job queue, ETA, RTF, chapter splitting
  tts_client.py          tiny-vanya Speech (ONNX) and FFmpeg
  book_parser.py         txt/fb2/fb2.zip parser and splitting
  config.py              paths and defaults
  static/                index.html, app.js, styles.css
tools/
  fetch_models.ps1       manual ONNX download with SHA256 checks
TinyVanyaAudiobook.spec   PyInstaller config
build.bat                exe build script
```

## Licenses

App code is MIT ([LICENSE](LICENSE)). Tiny Vanya: code Apache‑2.0, weights and stress dictionary under [Dialogs OpenRAIL](https://huggingface.co/datasets/langswap/dialogs-ru-emotional-conversations) (commercial use allowed subject to Section 2). eSpeak NG is GPL‑3.0 (external runtime dependency), FFmpeg is LGPL/GPL. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Please don't use the voices to impersonate real people.
