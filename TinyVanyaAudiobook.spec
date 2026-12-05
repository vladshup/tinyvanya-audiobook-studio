# -*- mode: python ; coding: utf-8 -*-
import sys
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

sys.setrecursionlimit(10000)

# Импорты внутри tiny_vanya ленивые — PyInstaller их не видит, добавляем явно.
hidden = [
    'fastapi', 'pydantic', 'requests',
    'tiny_vanya', 'tiny_vanya.onnx_infer', 'tiny_vanya.text', 'tiny_vanya.config',
    'tiny_vanya.segments', 'tiny_vanya.intonation', 'tiny_vanya.bilingual',
    'num2words', 'phonemizer', 'phonemizer.backend',
    'phonemizer.backend.espeak.wrapper', 'espeakng_loader', 'dizione',
    'onnxruntime', 'soundfile',
] + collect_submodules('uvicorn')

datas = [('app/static', 'static')]
datas += collect_data_files('tiny_vanya')
# dizione.identity() hashes its .py sources byte for byte; PyInstaller puts only
# bytecode into the PYZ, so ship the sources as data or the ONNX metadata check fails.
datas += collect_data_files('dizione', include_py_files=True)
datas += collect_data_files('espeakng_loader')
# phonemizer -> segments -> csvw -> rdflib -> language_tags читает свои JSON-таблицы
for package in ('language_tags', 'csvw', 'segments', 'rdflib', 'babel'):
    datas += collect_data_files(package)

a = Analysis(
    ['app/server.py'],
    pathex=['app'],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=['torch', 'torchaudio', 'transformers', 'librosa', 'matplotlib'],
)

pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name='TinyVanyaAudiobook',
    debug=False,
    strip=False,
    upx=False,
    console=False,
    icon=None,
)
