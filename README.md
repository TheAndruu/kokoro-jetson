# kokoro-jetson

Kokoro-82M text to speech for Jetson Orin on JetPack 7.2, written directly in CUDA. No PyTorch, cuDNN, cuBLAS or cuFFT.

## Run

You need a Jetson Orin on JetPack 7.2 with Docker and the NVIDIA container runtime. The model and voices are in the image.

    docker run -d --name kokoro --restart unless-stopped --gpus all -p 127.0.0.1:8880:8880 ghcr.io/theandruu/kokoro-jetson:stable

Or with Docker Compose:

```yaml
services:
  kokoro:
    image: ghcr.io/theandruu/kokoro-jetson:stable
    restart: unless-stopped
    gpus: all
    ports:
      - "127.0.0.1:8880:8880"
```

Try it:

    curl http://127.0.0.1:8880/v1/audio/speech -H 'Content-Type: application/json' \
      -d '{"model":"kokoro","voice":"af_heart","input":"Hello there."}' -o hello.mp3

There is no authentication, so keep it on localhost or behind a proxy that adds it.

## Why not Kokoro-FastAPI?

[Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) is a good, fuller-featured server, but it brings PyTorch and its CUDA libraries with it. On an 8 GB Jetson, where the GPU shares memory with everything else, that is a lot. This project does one job with a tenth of the disk space and less than half the memory.

Both measured on a Jetson Orin Nano 8GB (MAXN_SUPER, JetPack 7.2.2), one at a time, with the same texts:

| | Kokoro-FastAPI | kokoro-jetson |
|---|---|---|
| Image size | 13.5 GB | **1.33 GB** |
| Peak memory, 1 to 3 users | 2.8 GB | **1.0 to 1.3 GB** |
| Startup | 27 s | **7 s** |
| 16 s paragraph, first audio | 0.61 s | **0.50 s** |
| 16 s paragraph, finished | **0.95 s** | 1.36 s |
| 2 minutes of speech, finished | **7.0 s** | 9.8 s |
| 2 minutes of speech, 3 users at once | **21 s** | 29 s |

PyTorch finishes sooner, but both are far faster than playback, and streams here stayed ahead of playback with three users. Given the same random noise, the audio matches PyTorch almost exactly (correlation above 0.99999).

The Kokoro-FastAPI image was built from its source with PyTorch 2.15 for CUDA 13.2, to match JetPack 7.2. Its published images were not tested.

Choose Kokoro-FastAPI if you need other languages, word timestamps, AAC, a web page or hardware other than Orin.

## API

- `POST /v1/audio/speech`: `input`, `voice`, `response_format` (mp3, opus, flac, wav, pcm), `speed` (0.25 to 4), `stream`
- `GET /v1/models`, `GET /v1/audio/voices`, `GET /health`
- Voices can be mixed: `af_bella(2)+af_sky(1)`. OpenAI names such as `alloy` map to a Kokoro voice.
- mp3, opus and pcm stream by default, wav with `"stream": true`. flac is always sent whole.
- Streamed mp3 has no gapless information, so players add a few hundredths of a second of silence. Use wav, pcm or opus if exact timing matters.
- Long responses that are not streamed are built in `/tmp`, not in memory.

Settings (environment): `HOST`, `PORT`, `MAX_CHARS`, `MAX_REQUESTS`.

## Limits

English text only. Built for `sm_87` (Orin); change `-arch` in the Makefile for other GPUs. No AAC, word timestamps or web page.

## Build it yourself

Create `weights/` once (about 350 MB). This downloads the official model, checks it and converts it. Then build:

    tools/get_weights.sh
    docker build -t kokoro-jetson:local .

## Layout

`src/engine.cu` model, `src/kokoro.py` wrapper, `src/text.py` pronunciation and splitting, `src/server.py` API.
`tests/golden.py` (PyTorch reference) then `tests/parity.py` compare stage by stage; set `NOISY=1` on both for the strict comparison.
The reference model is read from `KOKORO_SRC` (default `Kokoro-82M`).
`tests/ahead.py` checks background generation without a GPU. `tests/api.py` checks a running server, `tests/load.py` measures speed and memory.
`check/ballast.py` (after `make build/libfloor.so`) drains the driver's pool of freed memory, which otherwise hides up to about 800 MB of GPU use from `MemAvailable`.

## Publishing images

GitHub can build the image but has no Orin GPU to test it on, so new builds are never marked `stable` automatically.

1. Create a GitHub release with a new `v*` tag, such as `v1.0.1`, or run the **Build image** workflow. It publishes `candidate` and `sha-<first 12 characters of the commit>`.
2. Test that exact image on a Jetson, next to any running copy. `tests/api.py` needs Python with `numpy` and `soundfile`:

       docker run -d --name kokoro-test --gpus all -p 127.0.0.1:8881:8880 ghcr.io/theandruu/kokoro-jetson:sha-0123456789ab
       python tests/api.py http://127.0.0.1:8881
       docker rm -f kokoro-test

3. Run the **Promote image** workflow with the `sha-` tag and the version, such as `1.0.1`. It tags the same image `stable` and `1.0.1` without rebuilding it.

## License

This repository is under the Apache License 2.0, see [LICENSE](LICENSE). The model design and weights come from [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), also Apache 2.0.

The container image also includes other software, notably espeak-ng and phonemizer under GPL 3. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Copies of the licenses are in `/licenses` in the image.
