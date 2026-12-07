# Third-party notices

This application bundles or downloads the following third-party components.

## Tiny Vanya (model and Python package)

- Source: <https://huggingface.co/region23/tiny-vanya>
- Code (including the `tiny_vanya` wheel and the derived `tiny-voca` recipe): **Apache License 2.0**.
- Model weights (ONNX graphs) and the stress/homograph dictionaries: **Dialogs OpenRAIL** —
  <https://huggingface.co/datasets/langswap/dialogs-ru-emotional-conversations>.
  Commercial use is allowed, subject to the use restrictions in Section 2 of that license;
  the same restrictions apply to anyone the model is passed on to.
- The teacher model used during training, Qwen3-TTS, is Apache-2.0.
- The ё dictionary comes from RUAccent (MIT). `dizione` is Apache-2.0; CMUdict has a BSD-style license.
- Training texts (Tatoeba, Common Voice, Russian Wikipedia) are not redistributed.

Please do not use the voices to impersonate real people or to pass synthetic speech off as real.

## eSpeak NG

Used at runtime by the `tiny_vanya` text front end through `phonemizer-fork` and
`espeakng-loader`. eSpeak NG is **GPL-3.0**; it is an external runtime dependency
and is not part of this project's source code.

## FFmpeg

Downloaded on first launch into `runtime/ffmpeg/` for MP3 encoding. FFmpeg is
licensed under **LGPL 2.1+** or **GPL 2+** depending on the build configuration;
the essentials build from gyan.dev is used here. See <https://ffmpeg.org/legal.html>.

## Duration Guard

`app/duration_guard.py` adapts the `duration_scale` / abnormal-pause detection approach from **Tiny-Vanya-GUI 0.3** by azimutspb (published on 4PDA, <https://4pda.to/forum/index.php?showtopic=1110815>). The upstream project is distributed under Apache-2.0 together with the Tiny Vanya code. No model files are modified: a patched ONNX copy is cached separately.

## ONNX Runtime GPU, CUDA and cuDNN

The exe bundles `onnxruntime-gpu` (MIT) with `nvidia-*` pip wheels providing
CUDA 13 runtime and cuDNN 9. These components are distributed under the
NVIDIA CUDA Toolkit License and the NVIDIA cuDNN License respectively; see
<https://docs.nvidia.com/cuda/cuda-toolkit-license/> and
<https://docs.nvidia.com/deeplearning/cudnn/sdksupport/license/>.
GPU mode enables the `cudnn_conv1d_pad_to_nc1d=1` execution-provider option.

## Python runtime dependencies

FastAPI, Uvicorn, Pydantic, Requests, PyInstaller (MIT/BSD/Apache licenses),
ONNX Runtime (MIT), NumPy (BSD-3-Clause), soundfile (BSD-3-Clause),
num2words (MIT), phonemizer-fork (MIT).
