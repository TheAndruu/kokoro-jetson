# Third-party notices

The source in this repository is under the Apache License 2.0. The container image also contains the software below, under its own licenses. License texts are in `/licenses` in the image, and in each Python package's `dist-info` folder under `/venv`.

## Kokoro-82M (Apache 2.0)

Model weights and voices by hexgrad: https://huggingface.co/hexgrad/Kokoro-82M, revision `f3ff3571791e39611d31c381e3a41a3af07b4987`.

**Changes:** the weights and 54 voices were converted to a different file layout by `tools/convert.py`. Weight normalization was folded in and the upsampling layers were rearranged. Precision was not reduced. `src/engine.cu` and `src/text.py` reimplement the model and text splitting from the [kokoro](https://github.com/hexgrad/kokoro) package (Apache 2.0), which builds on [StyleTTS 2](https://github.com/yl4579/StyleTTS2) (MIT).

The model's authors credit these datasets used in training: [Koniwa](https://github.com/koniwa/koniwa) (CC BY 3.0) and [SIWIS](https://datashare.ed.ac.uk/handle/10283/2353) (CC BY 4.0).

## GPL 3.0 or later

| Software | Source code |
|---|---|
| espeak-ng 1.52.0, as packaged by espeakng-loader 0.2.4 | https://github.com/espeak-ng/espeak-ng/tree/1.52.0 and https://github.com/thewh1teagle/espeakng-loader |
| phonemizer-fork 3.3.2 | https://pypi.org/project/phonemizer-fork/3.3.2/#files |

They are used unmodified, for words missing from the main pronunciation dictionary.

## LGPL

| Software | Source code |
|---|---|
| libsndfile 1.2.2 (LGPL 2.1), as packaged by soundfile 0.14.0. Includes LAME, mpg123, FLAC, Ogg, Vorbis and Opus | https://github.com/libsndfile/libsndfile and https://github.com/bastibe/libsndfile-binaries |
| num2words 0.5.14 (LGPL 2.1) | https://github.com/savoirfairelinux/num2words |

## MPL 2.0

certifi (https://github.com/certifi/python-certifi) and parts of tqdm (https://github.com/tqdm/tqdm), unmodified.

## NVIDIA CUDA runtime

`libkokoro.so` is linked with NVIDIA's `libcudart_static`, which the [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/) lists as redistributable. No other part of the CUDA Toolkit is in the image. The GPU driver comes from the host.

## Other Python packages

misaki (Apache 2.0), spaCy and en_core_web_sm (MIT), NumPy (BSD) and the remaining packages in `requirements.txt` are under permissive licenses. The base system is Ubuntu 24.04, with package licenses in `/usr/share/doc`.
