# Running on an NVIDIA Jetson (JetPack 5)

Tested target: AGX Xavier 32 GB, L4T R35 / JetPack 5, CUDA 11.4, Ubuntu 20.04.
`Containerfile.jetson` builds on NVIDIA's `l4t-cuda:11.4.19` images and
`compose.jetson.yml` runs the stack without local-infra or the ARP/DNS helper.

## What the image contains

- Python 3.12 (standalone build installed by uv; Ubuntu 20.04 only has 3.8).
- whisper.cpp v1.9.6: `whisper-server` and `whisper-cuda` for the Volta GPU
  (sm_72, `GGML_CUDA_NO_VMM`), and `whisper-cli` for the Carmel CPU
  (`armv8.2-a+fp16`). v1.9.6 is verified with nvcc 11.4.315. Re-verify before
  bumping it, because newer ggml may need CUDA 12 headers.
- Transcription goes to the resident `whisper-server` (the `nest-stt` service),
  which keeps the model on the GPU. A fresh GPU process costs about 4 s of
  CUDA set-up per request on a Xavier, more than the transcription itself. If
  `nest-stt` is down, the assistant falls back to the CPU `whisper-cli`.
  Decoding is greedy (`STT_BEAM_SIZE=1`, `STT_BEST_OF=1`); whisper-cli's
  default 5-wide beam search does five times the decoder work.
- Silero/Pocket TTS on CPU torch 2.11.0+cpu (aarch64 wheel), run through
  `/usr/local/bin/fast-tts-python`. That wrapper preloads sentencepiece's
  libgomp to avoid a glibc 2.31 static-TLS failure on aarch64.

## Prerequisites on the Jetson

- Docker with the NVIDIA container runtime (part of JetPack), and the
  `docker compose` plugin.
- The language model runs separately, e.g. Ollama on the host. The containers
  use host networking, so `http://127.0.0.1:11434/v1` reaches it.
- Router: DNS for the Nest's Google hostnames points at the Jetson, and the
  Nest is blocked from the WAN by MAC address, so IPv6 is covered too.

## Setup

Run everything from the repo root. `compose.jetson.yml` mounts `./.env`,
`./data`, `./proxy-config` and `./models/...` relative to its own directory:

```
local-nest-mini/
├── compose.jetson.yml
├── .env
├── data/
├── proxy-config/
└── models/
    ├── stt/futo-base.en.bin
    └── fast-tts/        (5 files)
```

```sh
git clone -b jetson-l4t git@github.com:garyschulte/local-nest-mini.git
cd local-nest-mini
docker compose -f compose.jetson.yml build

mkdir -p data models/stt models/fast-tts proxy-config
# Speech recognition model: FUTO's ACFT fine-tune of base.en, converted to
# ggml. ACFT models handle the shortened --audio-ctx window the assistant uses;
# stock models can loop or repeat words there. Writes models/stt/futo-base.en.bin.
docker run --rm -v "$PWD:/repo" localhost/local-nest-mini:jetson \
  bash /repo/host/convert-futo-stt.sh base.en
# TTS models (Silero ru + Pocket en; all five files are required).
docker run --rm -v "$PWD:/repo" localhost/local-nest-mini:jetson \
  fast-tts-python -I /repo/host/download-fast-tts.py
# mitmproxy state directory (the eMudhra signing chain ships with mitmproxy).
docker run --rm -v "$PWD/proxy-config:/app/proxy-config" localhost/local-nest-mini:jetson \
  python -c 'from mitmproxy import certs; certs.CertStore.from_store("/app/proxy-config", "mitmproxy", 2048)'
```

To use another model (for example `small.en`, slower but more accurate), convert
it the same way and set `STT_MODEL=/app/models/stt/futo-small.en.bin` in `.env`.

Create `.env`:

```sh
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=gemma4:e4b
LLM_API=chat_completions
LLM_REASONING_EFFORT=none
LLM_STREAMING=0
PLAYER_ENABLED=0
ASSISTANT_LANG=en
TTS_BACKEND=silero_pocket
OUTPUT_MODE=native
```

Redirect the Nest's HTTPS/HTTP to the proxy ports (Nest address only):

```sh
sudo iptables -t nat -A PREROUTING -s 192.168.8.174 -p tcp --dport 443 -j REDIRECT --to-ports 18445
sudo iptables -t nat -A PREROUTING -s 192.168.8.174 -p tcp --dport 80  -j REDIRECT --to-ports 18081
```

These rules do not survive a reboot. Persist them with `iptables-persistent`
or a systemd unit.

## Run

```sh
docker compose -f compose.jetson.yml up -d
docker compose -f compose.jetson.yml logs -f
```

`nest-s3` needs `data/native-template.bin`, a captured native reply from your
own Nest. It fails its health check without one, and `nest-proxy` then won't
start. Monitor: `http://<jetson>:53412`. It has no authentication and is
exposed on the LAN; set `MONITOR_HOST: 127.0.0.1` in the compose file to keep
it local.

`nest-stt` logs `whisper-server ready and warm` after loading the model and
running one warm-up transcription. Test it directly:

```sh
curl -s localhost:8178/inference -F file=@data/jfk.wav -F response_format=json
time curl -s --data-binary @data/jfk.wav 'localhost:8099/transcribe?lang=en'
```

`tegrastats` on the host shows GPU (GR3D) load during a request. If
`nest-stt` is down, `nest-assistant` logs `whisper_server_failed` and uses the
CPU `whisper-cli`.
