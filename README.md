# kokoro-jetson

Kokoro-82M text to speech for Jetson Orin on JetPack 7.2, written directly in CUDA. No PyTorch, cuDNN, cuBLAS or cuFFT.

## Build and run

Create `weights/` once (about 350 MB). This downloads the official model, checks it and converts it:

    tools/get_weights.sh

Then build and start the container:

    docker build -t kokoro-jetson:local .
    docker run -d --name kokoro --gpus all -p 127.0.0.1:8880:8880 kokoro-jetson:local

    curl http://127.0.0.1:8880/v1/audio/speech -H 'Content-Type: application/json' \
      -d '{"model":"kokoro","voice":"af_heart","input":"Hello there."}' -o hello.mp3

There is no authentication, so keep it on localhost or behind a proxy that adds it.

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

## Layout

`src/engine.cu` model, `src/kokoro.py` wrapper, `src/text.py` pronunciation and splitting, `src/server.py` API.
`tests/golden.py` (PyTorch reference) then `tests/parity.py` compare stage by stage; set `NOISY=1` on both for the strict comparison.
The reference model is read from `KOKORO_SRC` (default `Kokoro-82M`).
`tests/ahead.py` checks background generation without a GPU. `tests/api.py` checks a running server, `tests/load.py` measures speed and memory.
`check/ballast.py` (after `make build/libfloor.so`) drains the driver's pool of freed memory, which otherwise hides up to about 800 MB of GPU use from `MemAvailable`.

## Publishing images

GitHub can build the image but has no Orin GPU to test it on, so new builds are never marked `stable` automatically.

1. Run the **Build image** workflow, or push a `v*` tag. It publishes `candidate` and `sha-<commit>`.
2. On a Jetson, run the candidate and check it with `python tests/api.py http://127.0.0.1:8880`.
3. Run the **Promote image** workflow with that `sha-` tag to mark the same image `stable`.

## License

This repository is under the Apache License 2.0, see [LICENSE](LICENSE). The model design and weights come from [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), also Apache 2.0.

The container image also includes other software, notably espeak-ng and phonemizer under GPL 3. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Copies of the licenses are in `/licenses` in the image.
