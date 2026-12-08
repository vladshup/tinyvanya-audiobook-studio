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
# CUDA 13 / cuDNN 9 из onnxruntime-gpu[cuda,cudnn]. ORT ищет эти DLL по имени,
# поэтому кладём их в корень бандла (_MEIPASS добавляется в PATH загрузчиком).
import site
from pathlib import Path
_seen = set()
for _base in site.getsitepackages():
    _nv = Path(_base) / 'nvidia'
    if _nv.is_dir():
        for _dll in _nv.rglob('*.dll'):
            if _dll.name not in _seen:
                _seen.add(_dll.name)
                datas.append((str(_dll), '.'))

# Demagog-RS: словари и CPU-CLI вшиваются в exe, распаковка при первом запуске.
_demagog_zip = Path(SPECPATH) / 'vendor' / 'demagog-rs' / 'Demagog-RS-0.1.16-win64.zip'
if _demagog_zip.is_file():
    datas.append((str(_demagog_zip), 'demagog-rs.zip'))
else:
    print('WARNING: Demagog-RS zip not found — runtime will download it')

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
