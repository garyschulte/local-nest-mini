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
or a systemd unit. REDIRECT delivers to the Jetson's LAN address, so the proxy
listens on `0.0.0.0` (`PROXY_LISTEN_HOST` in the compose file). Ports 18445 and
18081 are therefore reachable from the LAN too; they only answer locally or
refuse, but firewall them to the Nest if other devices are untrusted.

## Run

```sh
docker compose -f compose.jetson.yml up -d
docker compose -f compose.jetson.yml logs -f
```

`nest-s3` needs `data/native-template.bin`, a captured native reply from your
own Nest (see [Capture the reply template](#capture-the-reply-template)). Without
it `nest-assistant` reports unhealthy (`/health` → `native_template: false`) and
`nest-s3`/`nest-proxy` don't start. Monitor: `http://<jetson>:53412`. It has no authentication and is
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

## Capture the reply template

The Nest only plays replies that look exactly like Google's: an HTTP/2 gRPC
stream of protobuf frames carrying conversation state and arbitration data
besides the audio. `app/native.py` builds each local reply from one real
captured Google reply, `data/native-template.bin`, replacing only the audio.
It comes from your own device and account, so it is not in the repo.

Capture mode sets `ALLOW_GOOGLE_UPSTREAM=1` on the proxy, because the Nest will
not start a voice turn until its control plane works. A narrower allowlist was
tried first and failed: the Nest retries `play.googleapis.com` and
`homeplatformmesh-pa.googleapis.com` indefinitely and never opens the Assistant
stream. Both pin their certificates and reject the forged chain, so they are
listed in `PASSTHROUGH_HOSTS` and tunnelled as raw TCP, never decrypted.

Still blocked during capture, by `BLOCK_HOSTS` and the firmware path rules in
`nest_relay.py`: `dl.google.com`, `ota.googlezip.net`, `redirector.gvt1.com`,
`update.googleapis.com`, any path with `/edgedl/`, `/ota/` or `/service/update2`,
and anything ending `.zip`, `.bin`, `.img` or `.crx`. Check
`eureka_info` reports `has_update: false` before starting, and keep the window
short. The Nest keeps its WAN block throughout; the Jetson makes the Google
connections on its behalf. During capture the Nest still speaks the local
answer, because the relay swaps Google's audio for the assistant's.

The Jetson must resolve Google hostnames to real Google addresses, or the relay
and the tunnels connect back to the Jetson itself. Scope the AdGuard rewrites to
the Nest as a client and check from the Jetson:

```sh
dig +short assistant-s3-pa.googleapis.com play.googleapis.com
```

A Nest with no WAN access also has no clock: it has no battery-backed RTC, and
it resolves `time.google.com`, which the AdGuard rewrite points at the Jetson.
Without a local NTP server every TLS handshake fails with
`certificate_unknown`, because each certificate falls outside its validity
window. Run chrony on the Jetson with `allow <lan>/24` and `local stratum 10`
(the second line is required, or chrony will not serve clients until it has
synced upstream itself).

```sh
docker compose -f compose.jetson.yml stop nest-s3 nest-proxy
docker compose -f compose.jetson.yml --profile capture up -d \
  nest-stt nest-assistant nest-s3-capture nest-proxy-capture
docker compose -f compose.jetson.yml logs -f nest-s3-capture nest-proxy-capture
```

Ask the Nest a question that gets a spoken answer ("Hey Google, what is the
capital of France?"). `nest-s3-capture` logs `s3_request` and `s3_response`.
Then install the template and return to offline mode:

```sh
docker compose -f compose.jetson.yml exec nest-assistant python -m app.capture_template --list
docker compose -f compose.jetson.yml exec nest-assistant python -m app.capture_template
docker compose -f compose.jetson.yml --profile capture stop nest-s3-capture nest-proxy-capture
docker compose -f compose.jetson.yml up -d
```

`app.capture_template` picks the newest saved reply that contains speech and
that `build_response` accepts, and copies it to `data/native-template.bin`
(mode 0600). Setup and control streams have no audio and are skipped. If
`nest-proxy-capture` logs `upstream_blocked` for a host the Nest needs to get
an answer, add exactly that host/path to `UPSTREAM_ALLOW` and retry.
