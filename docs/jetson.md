# Running on an NVIDIA Jetson (JetPack 5)

Tested target: AGX Xavier 32 GB, L4T R35 / JetPack 5, CUDA 11.4, Ubuntu 20.04.
`Containerfile.jetson` builds on NVIDIA's `l4t-cuda:11.4.19` images and
`compose.jetson.yml` runs the stack without local-infra or the ARP/DNS helper.

## What the image contains

- Python 3.12 (standalone build installed by uv; Ubuntu 20.04 only has 3.8).
- whisper.cpp v1.9.6, built twice: `whisper-cli` for the Carmel CPU
  (`armv8.2-a+fp16`) and `whisper-cuda` for the Volta GPU (sm_72,
  `GGML_CUDA_NO_VMM`). `server.py` tries `WHISPER_GPU_BIN` first and falls
  back to `WHISPER_BIN`. Without a GPU, `whisper-cuda` also runs on the CPU.
  v1.9.6 is verified with nvcc 11.4.315. Re-verify before bumping it, because
  newer ggml may need CUDA 12 headers.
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

```sh
git clone -b jetson-l4t git@github.com:garyschulte/local-nest-mini.git
cd local-nest-mini
docker compose -f compose.jetson.yml build

mkdir -p data models/stt models/fast-tts proxy-config
# Speech recognition model (FUTO's ACFT fine-tunes handle the shortened
# --audio-ctx window better than stock models, which can repeat the last words).
curl -L -o models/stt/ggml-base.en.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin
# TTS models (Silero ru + Pocket en; all five files are required).
docker run --rm -v "$PWD:/repo" localhost/local-nest-mini:jetson \
  fast-tts-python -I /repo/host/download-fast-tts.py
# mitmproxy state directory (the eMudhra signing chain ships with mitmproxy).
docker run --rm -v "$PWD/proxy-config:/app/proxy-config" localhost/local-nest-mini:jetson \
  python -c 'from mitmproxy import certs; certs.CertStore.from_store("/app/proxy-config", "mitmproxy", 2048)'
```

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

Check GPU transcription after a request: `nest-assistant` logs show
`whisper-cuda` timings, and `tegrastats` on the host shows GPU load.
