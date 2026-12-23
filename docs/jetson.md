# Running on an NVIDIA Jetson (JetPack 5)

Tested target: AGX Xavier 32 GB, L4T R35 / JetPack 5, CUDA 11.4, Ubuntu 20.04,
against a Nest Audio (cast firmware 3.78.540761).

`Containerfile.jetson` builds on NVIDIA's `l4t-cuda:11.4.19` images and
`compose.jetson.yml` runs the stack. There is no network helper on the host:
the router does the DNS redirection and `iptables` the port redirection.

## What the image contains

- Python 3.12 (standalone build installed by uv; Ubuntu 20.04 only has 3.8).
- whisper.cpp v1.9.6: `whisper-server` for the Volta GPU (sm_72,
  `GGML_CUDA_NO_VMM`), and `whisper-cli` for the Carmel CPU
  (`armv8.2-a+fp16`) as the fallback when `nest-stt` is down. v1.9.6 is verified with nvcc 11.4.315. Re-verify before
  bumping it, because newer ggml may need CUDA 12 headers.
- Transcription goes to the resident `whisper-server` (the `nest-stt` service),
  which keeps the model on the GPU. A fresh GPU process costs about 4 s of
  CUDA set-up per request, more than the transcription itself. If `nest-stt` is
  down, the assistant falls back to the CPU `whisper-cli`. Decoding is greedy
  (`STT_BEAM_SIZE=1`, `STT_BEST_OF=1`); whisper-cli's default 5-wide beam
  search does five times the decoder work for no useful gain on short commands.
- Speech on the CPU: Piper (onnxruntime), run by `/usr/local/bin/fast-tts-python`
  in its own environment. English only.

## Host prerequisites outside this project

Five things must be true on the network and on the Jetson before any of this
works. None of them live in this repo, and each one produces a confusing
failure when missing. See [Troubleshooting](#troubleshooting) for the symptoms.

Throughout, substitute your own values. The addresses below are from the
`192.0.2.0/24` documentation range and will not work as-is:

```sh
NEST_MAC=aa:bb:cc:dd:ee:ff      # the speaker's MAC
NEST_IP=192.0.2.10              # the speaker's address
JETSON_IP=192.0.2.2             # this host
LAN=192.0.2.0/24                # your LAN subnet
```

### 1. DNS: point the Nest's Google lookups at the Jetson

The speaker must resolve Google hostnames to the Jetson. This setup uses
AdGuard Home on a GL.iNet router, with rewrites for `google.com`,
`googleapis.com` and `gstatic.com`, plus AAAA blocked so it cannot bypass them
over IPv6.

**Scope the rewrites to the Nest as a client.** If they apply globally, the
Jetson resolves the same names to itself, and both the S3 relay and the
passthrough tunnels connect back to the Jetson in a loop. Verify from the
Jetson that it still sees the real addresses:

```sh
dig +short assistant-s3-pa.googleapis.com play.googleapis.com
```

Those must be real Google addresses, never `$JETSON_IP`.

### 2. Block the Nest from the WAN, by MAC

The speaker must not reach Google directly, or it bypasses everything here and
may take a firmware update that closes the eMudhra hole permanently. On the
router (LuCI → Network → Firewall → Traffic Rules), reject lan→wan.

**Match on MAC, not IP.** A source-IPv4 rule leaves IPv6 open, and the Nest
will happily use it — that was the original failure here.

### 3. Redirect the Nest's 443/80 to the proxy ports

The speaker connects to ports 443 and 80. The proxy listens on 18445 and 18081.
On the Jetson:

```sh
for mac in $NEST_MAC; do
  sudo iptables -t nat -A PREROUTING -m mac --mac-source $mac -p tcp --dport 443 -j REDIRECT --to-ports 18445
  sudo iptables -t nat -A PREROUTING -m mac --mac-source $mac -p tcp --dport 80  -j REDIRECT --to-ports 18081
done
sudo iptables -t nat -S PREROUTING | grep -i "$NEST_MAC"
```

MAC matching works because the Nest and the Jetson share a layer-2 segment; it
would not survive a router hop. Matching on MAC rather than IP means a DHCP
change does not break the setup.

These rules do not survive a reboot. Persist them with `iptables-persistent`
(`sudo netfilter-persistent save`) or a systemd unit. Re-running `-A` adds
duplicates, so check before re-adding.

REDIRECT delivers to the Jetson's LAN address, not loopback, so the proxy must
listen beyond loopback. `compose.jetson.yml` sets `PROXY_LISTEN_HOST=0.0.0.0`
for this; the default in `start-proxy.sh` stays `127.0.0.1` for the original
network-helper setup. Ports 18445 and 18081 are therefore reachable from the
whole LAN. They only answer locally or refuse, but firewall them to the Nest if
other devices on the network are untrusted.

### 4. Serve NTP from the Jetson

**A Nest with no WAN access has no clock.** There is no battery-backed RTC, so
on every boot it has no time until NTP succeeds. It resolves `time.google.com`,
which the AdGuard rewrite points at the Jetson, and sends NTPv3 there. With
nothing listening on UDP 123 it never gets a clock, every certificate falls
outside its validity window, and *every* TLS handshake fails with
`certificate_unknown` — including ones that worked minutes earlier.

```sh
sudo apt install chrony
grep -nE '^port|^allow|^local' /etc/chrony/chrony.conf   # remove any "port 0"
printf 'allow %s\nlocal stratum 10\n' "$LAN" | sudo tee -a /etc/chrony/chrony.conf
sudo systemctl restart chrony
sudo ss -lunp | grep :123        # want 0.0.0.0:123, not 127.0.0.1:123
chronyc tracking | head -3
date -u                          # the Jetson's own clock must be correct
```

`local stratum 10` is required: without it chrony refuses to serve clients
until it has synced upstream itself.

Confirm the speaker is being answered:

```sh
sudo tcpdump -ni any "udp port 123 and host $NEST_IP"
```

You want `Server` replies, not just `Client` requests. Note the consequence:
the speaker now depends on the Jetson for time permanently, so if the Jetson is
down when the speaker boots, the speaker will not work at all.

### 5. Ollama

The language model runs on the host, not in a container. The containers use
host networking, so `http://127.0.0.1:11434/v1` reaches it.

Run it as a systemd unit under the account that owns `~/.ollama`, or it will
not find your models:

```ini
[Unit]
Description=Ollama
After=network-online.target
Wants=network-online.target

[Service]
User=YOURUSER
Group=YOURUSER
SupplementaryGroups=video render
ExecStart=/usr/local/bin/ollama serve
Environment="HOME=/home/YOURUSER"
Environment="OLLAMA_HOST=127.0.0.1:11434"
Environment="OLLAMA_KEEP_ALIVE=-1"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

`OLLAMA_KEEP_ALIVE=-1` matters: a cold load costs 20–45 s on a Xavier.
`video`/`render` give access to the integrated GPU. Confirm with `ollama ps`
showing `100% GPU` and `UNTIL Forever`.

Also set the Jetson to maximum performance at boot, since neither setting
survives a reboot:

```sh
sudo nvpmodel -m 0 && sudo jetson_clocks
```

## Setup

Run everything from the repo root. `compose.jetson.yml` reads `./.env` and
`./config/settings.env`, and mounts `./config`, `./data`, `./proxy-config` and `./models/...` relative to its own directory, so
these paths are not optional:

```
local-nest-mini/
├── compose.jetson.yml
├── .env              (secrets only)
├── config/settings.env
├── data/
├── proxy-config/
└── models/
    ├── stt/futo-base.en.bin
    └── fast-tts/        (5 files, plus the Piper voice)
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
# TTS: the Piper voice (PIPER_VOICE, default en_GB-alba-medium), required; see
# "Which voice is answering" for a separate skill voice.
docker run --rm -v "$PWD:/repo" localhost/local-nest-mini:jetson \
  fast-tts-python -I /repo/host/download-fast-tts.py
# mitmproxy state directory (the eMudhra signing chain ships with mitmproxy).
docker run --rm -v "$PWD/proxy-config:/app/proxy-config" localhost/local-nest-mini:jetson \
  python -c 'from mitmproxy import certs; certs.CertStore.from_store("/app/proxy-config", "mitmproxy", 2048)'
```

To use another model (for example `small.en`, slower but more accurate), convert
it the same way and set `STT_MODEL=/app/models/stt/futo-small.en.bin` in `config/settings.env`.

Create `config/settings.env` (see [Settings](#settings)):

```sh
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=gemma4:e4b
LLM_API=chat_completions
LLM_REASONING_EFFORT=none
PLAYER_ENABLED=1
FAST_TTS_THREADS=3
```

and `.env`, for whichever of the secrets you use:

```sh
BRAVE_API_KEY=...
PANDORA_USER=...
PANDORA_PASSWORD=...
```

## Run

```sh
docker compose -f compose.jetson.yml up -d
docker compose -f compose.jetson.yml logs -f
```

Services, all on host networking:

| Service | Port | Role |
| --- | --- | --- |
| `nest-stt` | 127.0.0.1:8178 | resident whisper-server on the GPU |
| `nest-assistant` | 8099, monitor 53412 | STT → LLM → TTS pipeline |
| `nest-s3` | 127.0.0.1:18444 | Assistant gRPC endpoint, builds native replies |
| `nest-proxy` | 18445, 18081 | mitmproxy with the forged chain |

`nest-s3` needs `data/native-template.bin`, a captured reply from your own Nest
(see [Capture the reply template](#capture-the-reply-template)). Without it
`nest-assistant` reports unhealthy (`/health` → `native_template: false`) and
`nest-s3`/`nest-proxy` never start.

The monitor at `http://<jetson>:53412` shows per-stage timings and history.
Its **Conversation context** panel shows exactly what the model is sent before
each question (instructions, summary, then every held message, each
expandable), how many tokens that is, and has **Compact** and **Reset**
buttons, the same as saying "compact the conversation" and "forget this
conversation". It has **no authentication** and is exposed on the LAN; set
`MONITOR_HOST: 127.0.0.1` in the compose file and use an SSH tunnel if that
matters. Its microphone test needs HTTPS or `localhost`, so it only works
through the tunnel.

Test the pipeline without the Nest:

```sh
curl -s localhost:8099/health | jq .checks
curl -s -H 'Expect:' --data-binary @data/jfk.wav 'localhost:8099/transcribe'
curl -s localhost:8099/process -H 'content-type: application/json' -d '{"input":"What is the capital of France?"}'
curl -s localhost:8099/answer  -H 'content-type: application/json' -d '{"text":"Tell me a short joke"}'
```

The `-H 'Expect:'` is not optional for uploads — see
[Troubleshooting](#troubleshooting).

Other pipeline settings, rarely changed:

| Setting | Default | Meaning |
| --- | --- | --- |
| `WHISPER_SERVER_TIMEOUT` | 30 | seconds to wait for `nest-stt` before falling back to the whisper-cli binaries |
| `MAX_BODY` | 33554432 (32 MiB) | largest request body `nest-assistant` and its monitor accept, in bytes |
| `NATIVE_BITRATE` | `32k` | Opus bitrate of the audio in native replies |
| `S3_SILENCE` | 0.9 | seconds `nest-s3` waits after the last audio chunk before answering a turn that did not mark its own end |
| `S3_NO_SPEECH` | 5.0 | seconds of audio without speech after which `nest-s3` ends the turn quietly |

### Settings

There are two files:

- **`.env`** holds only secrets: `LLM_API_KEY`, `BRAVE_API_KEY`,
  `PANDORA_USER` and `PANDORA_PASSWORD`.
- **`config/settings.env`** holds everything else. It is in `.gitignore`.

```sh
cp config/settings.env.example config/settings.env
# then edit, for example:
#   S3_ENDPOINT_SILENCE=1.4
#   PIPER_VOICE=en_US-lessac-medium
```

Most settings apply within two seconds of saving, with no restart.
`nest-assistant` and `nest-s3` check the file every two seconds and log a
`settings_reloaded` event naming what changed (names only, not values):

```sh
docker compose -f compose.jetson.yml logs -f nest-assistant nest-s3 | grep settings_reloaded
```

A few settings are read only at start-up: Cast (`PLAYER_ENABLED`,
`CAST_HOSTS`, ...), the speech-to-text model and threads, extra skill modules,
the proxy's pinned hosts and `TZ`. They are the last section of
`config/settings.env.example`. After changing one, recreate the containers;
the image is not rebuilt:

```sh
docker compose -f compose.jetson.yml up -d
```

Until then the change is listed as `pending`, in the log and in
`curl -s localhost:8099/health | jq .settings`.

Wiring that must agree between services (ports, paths, `OUTPUT_MODE`) is set in
`compose.jetson.yml` and wins over both files; a line for it in `settings.env`
stays `pending`.

Compose mounts `config/` at `/app/config` in every container, so
`docker compose exec nest-assistant ls config` lists the same files as
`ls config` on the host.

A few changes have side effects:

- **`PIPER_VOICE`:** the new voice must already be in `models/fast-tts`. The
  first reply in it pays a one-off load. A voice that is not installed falls
  back to the voice the worker started with, and the monitor shows the voice
  that actually spoke.
- **`DLNA_URL`:** a change drops the old library and indexes the new server
  straight away.

#### The system prompt

The model's instructions are in `config/system-prompt.md`, a plain file in the
repo. Edit it while the stack runs and the next question uses it; the log shows
a `system_prompt_loaded` event. The web search instructions, which depend on
the search settings, are added after it in code.

A file that is empty or unreadable is ignored: the assistant keeps the last
prompt it loaded, and logs `system_prompt_unreadable` once. The image also
carries a copy in `/app/config`, which the mount hides; it is used only if
`config/` is not mounted. Point `SYSTEM_PROMPT_FILE` in
`config/settings.env` at another file to use that instead.

The prompt is tracked in git, unlike `settings.env`, so your changes show up in
`git diff`.

## Capture the reply template

The Nest only plays replies that look exactly like Google's: an HTTP/2 gRPC
stream of protobuf frames carrying conversation state and arbitration data
besides the audio. `app/native.py` builds each local reply from one real
captured Google reply, `data/native-template.bin`, replacing only the audio.
It comes from your own device and account, so it is not in the repo and is
written mode 0600.

### What reaches Google during capture

Capture mode sets `ALLOW_GOOGLE_UPSTREAM=1` on the proxy, because the Nest will
not start a voice turn until its control plane works. A narrower allowlist was
tried first and failed: the Nest retries `play.googleapis.com` and
`homeplatformmesh-pa.googleapis.com` indefinitely and never opens the Assistant
stream. Both pin their certificates and reject the forged chain, so they are
listed in `PASSTHROUGH_HOSTS` and tunnelled as raw TCP — never decrypted, so
the speaker validates genuine Google certificates.

Still blocked during capture, by `BLOCK_HOSTS` and the firmware path rules in
`nest_relay.py`: `dl.google.com`, `ota.googlezip.net`, `redirector.gvt1.com`,
`update.googleapis.com`, any path containing `/edgedl/`, `/ota/` or
`/service/update2`, and anything ending `.zip`, `.bin`, `.img` or `.crx`.

The passthrough tunnels are opaque by design, so check
`curl -s http://$NEST_IP:8008/setup/eureka_info | jq .has_update` reports
`false` before starting, and keep the window to a single question. The Nest
keeps its WAN block throughout; the Jetson makes the Google connections on its
behalf.

During capture the Nest still speaks the **local** answer, because the relay
swaps Google's audio for the assistant's. Hearing your own voice is the
end-to-end confirmation.

### Running it

```sh
docker compose -f compose.jetson.yml stop nest-s3 nest-proxy
docker compose -f compose.jetson.yml --profile capture up -d \
  nest-stt nest-assistant nest-s3-capture nest-proxy-capture
docker compose -f compose.jetson.yml logs -f --tail 5 \
  nest-s3-capture nest-proxy-capture | grep '"kind"' | grep -v generate_204
```

Ask one question that gets a spoken answer. The expected sequence is
`passthrough` for the pinned hosts, then `s3_local_route`, `s3_request`,
`s3_upload_complete`, `s3_segments`, `s3_response`.

Then install the template and return to offline mode:

```sh
docker compose -f compose.jetson.yml exec nest-assistant python -m app.capture_template --list
docker compose -f compose.jetson.yml exec nest-assistant python -m app.capture_template
docker compose -f compose.jetson.yml --profile capture stop nest-s3-capture nest-proxy-capture
docker compose -f compose.jetson.yml up -d
curl -s localhost:8099/health | jq .ok      # true
```

`app.capture_template` picks the newest saved reply from `data/streams/` that
contains speech and that `build_response` accepts. Setup and control streams
have no audio and are skipped. `--list` shows candidates without installing;
`--force` replaces an existing template.

If the Nest stalls on a host that is still blocked, the proxy logs
`upstream_blocked` with the exact host and path. If it fails the handshake for
a host, add that host to `PASSTHROUGH_HOSTS` and retry.

## Local OAuth token bootstrap

The Nest periodically refreshes a Cast token at
`clients3.google.com/cast/orchestration/googleoauthtoken`. `app/bootstrap.py`
answers it locally with an OAuth-shaped protobuf built from your device's own
linked account IDs, so the request never reaches Google. The wire format is
documented in `docs/cast-bootstrap.md`; no Google token is reused or fabricated.

It needs `data/offline-account-ids.json`, and **fails closed with HTTP 503 when
the file is missing** — which is easy to overlook, because nothing else
complains. The IDs travel in the client context of any captured S3 request, so
once you have run a voice turn through the proxy they are already in
`data/streams/`:

```sh
docker compose -f compose.jetson.yml exec nest-assistant python -m app.capture_account_ids --list
docker compose -f compose.jetson.yml exec nest-assistant python -m app.capture_account_ids
docker compose -f compose.jetson.yml up -d --force-recreate nest-proxy
```

`--list` shows which captures contain IDs without writing anything. The file is
written mode 0600 and the IDs are masked in the command's output, since they
identify your Google accounts. Like the template, it is excluded from Git and
from the image build context.

Confirm it is being used — you want `local_bootstrap`, not `local_bootstrap_error`:

```sh
docker compose -f compose.jetson.yml logs nest-proxy | grep local_bootstrap
```

`OFFLINE_BOOTSTRAP_ENABLED=0` disables the local answer entirely, which is what
the capture and init profiles do so the Nest can refresh against Google during
those windows.

## Local Cast base config

A rebooted Nest fetches
`clients3.google.com/cast/chromecast/device/baseconfig` and will not accept a
voice turn if it is answered with 503. The reply is about 620 KB of protobuf
wrapping JSON — Cast receiver flags, player versions, per-device-type defaults.
It is Google's global configuration rather than per-device data, so a captured
copy can be replayed to every speaker.

Capture it once by allowing the path upstream, then store and re-close:

```sh
set_env() { sed -i "/^$1=/d" config/settings.env; echo "$1=$2" >> config/settings.env; }

set_env UPSTREAM_ALLOW clients3.google.com/cast/chromecast
docker compose -f compose.jetson.yml up -d --force-recreate nest-proxy
# reboot the Nest so it fetches it, then:
docker compose -f compose.jetson.yml exec nest-proxy python -m app.capture_baseconfig --list
docker compose -f compose.jetson.yml exec nest-proxy python -m app.capture_baseconfig
sed -i '/^UPSTREAM_ALLOW=/d' config/settings.env
docker compose -f compose.jetson.yml up -d --force-recreate nest-proxy
```

It reads mitmproxy's own flow file (`PROXY_FLOW_FILE`, by default
`data/nest-traffic.mitm`), so no extra capture plumbing is needed — the reply is
already recorded. It stores the newest successful one as
`data/cast-baseconfig.bin`, mode 0600.

`nest_relay.py` then serves those bytes for that exact path in offline mode,
with no cloud connection. Confirm with:

```sh
docker compose -f compose.jetson.yml logs nest-proxy | grep local_baseconfig
```

It is a snapshot and is never refreshed, which is the intent. Two fetches by
the same device differ slightly, so there is no canonical copy; any recent one
works. Re-capture if a new device model or firmware needs different config.
Without the file the path fails closed with 503, exactly as before.

## Onboarding an additional speaker

A speaker whose cloud state is stale — one that has been unplugged for a while,
or that was never part of a capture window — will not accept a voice turn even
though TLS succeeds. It says "Hm. Something went wrong. Try again in a few
seconds", and the proxy logs a retry loop against a control-plane host, for
example:

```
upstream_blocked  lycraservice-pa.googleapis.com  /nest.cloud.platform.lycra.LycraService/Update  → 503
```

It needs its control plane to reach Google once, exactly as the first speaker
did. It does **not** need its own template: `nest_relay.py` routes the Assistant
host to the local S3 server before it consults `ALLOW_GOOGLE_UPSTREAM`, so voice
turns are still answered locally from the existing `native-template.bin`.

The `init` profile runs a second proxy on ports 19445/19081 so you can do this
for one speaker without taking the others out of offline mode:

```sh
NEW_MAC=aa:bb:cc:dd:ee:ff
docker compose -f compose.jetson.yml --profile init up -d nest-proxy-init

# point only the new speaker at it
sudo iptables -t nat -D PREROUTING -m mac --mac-source $NEW_MAC -p tcp --dport 443 -j REDIRECT --to-ports 18445
sudo iptables -t nat -D PREROUTING -m mac --mac-source $NEW_MAC -p tcp --dport 80  -j REDIRECT --to-ports 18081
sudo iptables -t nat -A PREROUTING -m mac --mac-source $NEW_MAC -p tcp --dport 443 -j REDIRECT --to-ports 19445
sudo iptables -t nat -A PREROUTING -m mac --mac-source $NEW_MAC -p tcp --dport 80  -j REDIRECT --to-ports 19081

docker compose -f compose.jetson.yml logs -f nest-proxy-init | grep '"kind"' | grep -v generate_204
```

Wait for the control-plane retries to stop, then ask it a question. When it
answers locally, put it back on the offline proxy and stop the init proxy:

```sh
sudo iptables -t nat -D PREROUTING -m mac --mac-source $NEW_MAC -p tcp --dport 443 -j REDIRECT --to-ports 19445
sudo iptables -t nat -D PREROUTING -m mac --mac-source $NEW_MAC -p tcp --dport 80  -j REDIRECT --to-ports 19081
sudo iptables -t nat -A PREROUTING -m mac --mac-source $NEW_MAC -p tcp --dport 443 -j REDIRECT --to-ports 18445
sudo iptables -t nat -A PREROUTING -m mac --mac-source $NEW_MAC -p tcp --dport 80  -j REDIRECT --to-ports 18081
docker compose -f compose.jetson.yml --profile init stop nest-proxy-init
sudo netfilter-persistent save
```

The same firmware blocklist applies as during capture, so `dl.google.com` and
the other update hosts are still refused while the window is open. Check
`has_update: false` first and keep it short.

Also add the new speaker to the AdGuard rewrite client scope and to the
router's WAN reject rule, or none of the above applies to it.

`PROXY_HTTPS_PORT`, `PROXY_HTTP_PORT` and `PROXY_FLOW_FILE` are what make a
second proxy possible; each instance needs its own flow file.

## Control-plane hosts and reboots

**Nothing needs to reach Google.** A Nest Audio boots and answers entirely
locally once `data/cast-baseconfig.bin` exists. Reaching that took a long
investigation, written up in [nest-audio-offline.md](nest-audio-offline.md).

A running speaker tolerates its control-plane hosts failing; one that has just
booted does not, and the state it builds does **not** survive a power cycle.
Only one of those hosts turned out to be load-bearing.

| Host | Decryptable | Verdict |
| --- | --- | --- |
| `clients3.google.com/cast/chromecast/device/baseconfig` | yes | **required at boot** — served locally, see above |
| `play.googleapis.com` | no, pins | retries loudly; tolerated, leave refused |
| `homeplatformmesh-pa.googleapis.com` | no, pins | retries; tolerated, leave refused |
| `lycraservice-pa.googleapis.com` | yes | tolerated, leave refused |
| `www.googleapis.com` | no, pins | tolerated, leave refused |
| `mtalk.google.com` | n/a | push channel, not HTTP; tolerated |

Correctly refused and safe to leave refused, despite noisy retries:

| Host + path | What it is |
| --- | --- |
| `tools.google.com/service/update2` | Omaha firmware update check |
| `clients4.google.com/uma/v2` | usage metrics |
| `gcm-http.googleapis.com/c2dm/register3` | push registration |
| `android.clients.google.com/c2dm/register3` | push registration |

Note that `tools.google.com` cannot be opened with `UPSTREAM_ALLOW` even by
mistake: `/service/update2` is in the firmware blocklist, which is applied to
allowlisted hosts too.

The pinned hosts cannot be spoofed: we cannot decrypt them, so we cannot learn
their protocol, and the `app/bootstrap.py` approach used for `googleoauthtoken`
is unavailable. Fortunately none of them are required — on this device they
retry, fail and are ignored.

Two escape hatches remain for a device that does need them, both set in `config/settings.env`.
Neither is needed on a Nest Audio at firmware 3.78.540761:

```sh
# Tunnel listed hosts to Google as raw TCP, undecrypted, with upstream off.
PASSTHROUGH_ALWAYS=1
PASSTHROUGH_HOSTS=play.googleapis.com,homeplatformmesh-pa.googleapis.com

# Or refuse at the TCP layer instead of offering a certificate it rejects.
BLACKHOLE_HOSTS=homeplatformmesh-pa.googleapis.com,play.googleapis.com
```

`BLACKHOLE_HOSTS` was tried and made no difference: this device treats a dead
connection exactly like a certificate error. It is checked **before**
`PASSTHROUGH_HOSTS`, so a host in both is refused — which silently defeats a
passthrough test if a stale `BLACKHOLE_HOSTS` line is left in `config/settings.env`.

Restart the proxy after changing either:

```sh
docker compose -f compose.jetson.yml up -d --force-recreate nest-proxy
```

Proxy log lines carry a `client` field, so with several speakers on one proxy
you can tell which device is doing what:

```sh
docker compose -f compose.jetson.yml logs nest-proxy | grep '"kind"' | grep "$NEST_IP"
```

## Measured performance (AGX Xavier 32 GB)

Per voice turn, `gemma4:e4b` loaded and warm:

| Stage | Time | Notes |
| --- | --- | --- |
| STT (3 s command) | ~0.67 s | ~0.2 s ffmpeg + warm GPU whisper-server |
| LLM | ~1.9 s | ~0.5 s generation at ~18 tok/s; rest is Ollama overhead and history |
| TTS | ~0.3 s | Piper, ~0.1 s per second of audio |

STT was 8 s before the resident server; a cold CUDA whisper process per
request spends ~1.7 s on CUDA context setup and ~2.3 s on first-run
cuBLAS/kernel load, which is why it was slower than CPU and is no longer used.

Model selection, measured with `host/bench-ollama.sh`: `gemma4:e4b` is the best
capability/latency trade-off. `gemma4:e2b-it-q8_0` is ~0.5 s faster per answer
and noticeably less capable. `gemma4:26b` generates nearly as fast (15 tok/s)
but needs ~17 GB of the shared 32 GB and has slow first-turn prefill.

Speech is Piper (`en_GB-alba-medium`), measured on this board at about 0.1 s
per second of audio; the torch-based engines tried earlier (Pocket TTS,
OmniVoice) were 10 or more times slower here and have been removed. The
monitor's `tts` engine names the voice that spoke. `PIPER_VOICE` picks another
Piper voice (names as in `rhasspy/piper-voices`, e.g. `en_US-lessac-medium`);
re-run the TTS model download after changing it. If the voice's files are
missing the assistant can't speak, and `/health` reports `tts: false`.

Replies always stream sentence by sentence, so the first sentence is spoken
while the model is still writing the rest; later sentences need Cast
(`PLAYER_ENABLED=1`).

### Pushing speech to a speaker (Cast)

Voice turns are request/response: the speaker asks, the Jetson answers. To
speak *unprompted* — timers, alarms, notifications — the Jetson acts as a Cast
sender, launches the Default Media Receiver on the speaker and points it at a
generated WAV. That works offline because `nest_relay.py` serves the receiver
page and its SDK from disk.

One-time setup, on the Jetson from the repo root:

```sh
bash host/setup-cast.sh          # caches the receiver SDK into data/cast/
ls data/cast                     # three .js files
```

The script pins the SDK files by SHA-256 and fails if Google has changed them.

Then in `config/settings.env`:

```sh
PLAYER_ENABLED=1
CAST_HOSTS=192.0.2.10,192.0.2.11           # your speakers; the first is the default
PUBLIC_BASE_URL=https://www.gstatic.com/tts
```

`CAST_HOSTS` connects to each speaker directly by IP on port 8009, using the
speaker's own `eureka_info` for its identity, so no mDNS is needed. Without it
the player falls back to mDNS discovery of the device named `CAST_NAME`.

`PUBLIC_BASE_URL` is the address the **speaker** fetches audio from; the
Jetson never fetches it. `https://www.gstatic.com/tts` looks odd but is the
robust choice: AdGuard already points `www.gstatic.com` at the Jetson, the
speaker already trusts the forged certificate for it (the receiver page itself
loads from there), it is the same origin as the receiver page so there is no
mixed content, and `nest_relay.py` serves `/tts/` on any host. A plain
`http://<jetson-ip>:8099/tts` URL also reaches the files, but Chromium-based
receivers may upgrade it to HTTPS, which port 8099 does not speak.

Recreate the assistant and push something:

```sh
docker compose -f compose.jetson.yml up -d --force-recreate nest-assistant
curl -s localhost:8099/announce -H 'content-type: application/json' \
  -d "{\"text\":\"Hello from the Jetson.\",\"speaker\":\"$NEST_IP\"}" | jq
```

`speaker` takes an IP address or a Cast name and defaults to the first of
`CAST_HOSTS`. The response reports the Cast player state, and the monitor shows
the announcement as its own task.

Skills push the same way with `skills.announce(text, speaker=...)`, which is
what a timer skill would call when it fires.

With `PLAYER_ENABLED=1`, a voice reply's first sentence is the speaker's own
reply and the rest play over Cast as they are ready. Without it, all sentences
go into the native reply.

| Setting | Default | Meaning |
| --- | --- | --- |
| `CAST_TIMEOUT` | 10 | seconds to wait for a speaker to start playing, and the slack added to a clip's length while it plays |
| `CAST_DISCOVERY_TIMEOUT` | 3 | seconds of mDNS discovery when looking for a speaker by name |
| `CAST_CONNECT_TIMEOUT` | 3 | seconds to connect to a speaker |

#### Which speaker asked

The Assistant connection reaches `nest-s3` through the proxy's raw TCP tunnel,
so `nest-s3` only ever sees the proxy as its peer. To recover the speaker,
`nest_relay.py` records, for every tunnel it opens, the local port it used and
the speaker behind it, in `data/s3-peers/<port>` (removed when the tunnel
closes, and cleared at proxy start-up because ports get reused). That local
port is exactly the peer port `nest-s3` sees, so the lookup is exact rather
than a timing guess. `nest-s3` sends the speaker with each question, and skills
read it with `skills.current_speaker()`. HTTP requests can pass it as
`"speaker"`; without it, skills act on the default speaker.

### Timers and reminders

Handled locally by `app/timers.py`, so they are instant and do not depend on the
model understanding them. Cast playback must be set up (see above).

| Say | Does |
| --- | --- |
| "set a timer for 30 minutes and call it stretches and folds number 2" | named timer |
| "set a 10 minute timer called pasta" / "timer for 90 seconds" | timer, optionally named |
| "set a timer" | asks "For how long?" and takes the next duration you say |
| "remind me to take my pills in 20 minutes" / "remind me in an hour to call mom" | reminder |
| "(tell me) how much time is left (on the pasta timer)" / "how much longer" / "how long until the timer goes off" / "when will the timer go off" / "check the timer" / "what timers do I have" | remaining time |
| "cancel the pasta timer" / "cancel the 10 minute timer" / "cancel all timers" | cancel |
| "stop" / "silence the alarm" / "stop the timer" / "turn it off" | silence a ringing alarm |

Durations can be digits or words, and combinations: "an hour and a half",
"twenty five minutes", "1 hour 15 minutes", "half an hour". Anything that does
not parse as a duration falls through to the model.

When a timer expires, three beeps and a spoken line ("Your stretches and folds
number 2 timer is done.") are looped into one clip and cast to every speaker in
`CAST_HOSTS` for up to two minutes, or until silenced. Reminders ring for
thirty seconds. "Stop" with nothing ringing just answers "Okay"; "stop the
timer" with exactly one running cancels it.

**Saying "Hey Google" silences a ringing alarm**, as soon as the speaker starts
streaming your voice. That is not just convenience: `nest-s3` decides you have
finished speaking by listening for quiet, so with an alarm beeping in the room
it would wait out the full `S3_MAX_UTTERANCE` (12 s) and hand Whisper a clip
full of beeps. Silenced, the turn ends promptly and "stop" is heard cleanly.
Any request silences it, not only "stop". For the next 30 seconds, stop-style
phrases just say "Okay" — they will not cancel some other running timer. Each
loop of the alarm also ends in a 2.5 s pause, a quiet window in which the
speaker can hear its wake word.

| Setting | Default | Meaning |
| --- | --- | --- |
| `TIMER_ALARM_SECONDS` | 120 | how long a timer rings |
| `REMINDER_ALARM_SECONDS` | 30 | how long a reminder rings |
| `TIMER_SPEAKERS` | `origin` | `origin` (the speaker that set it; all of them if unknown), `all`, `default`, or a comma list |
| `TIMER_GRACE_SECONDS` | 300 | after a restart, still ring timers this overdue |

Timers are saved in `data/timers.json`, so recreating the container does not
lose them. Inspect or silence from a shell:

```sh
curl -s localhost:8099/timers | jq
curl -s localhost:8099/timers/stop -X POST -d '{}'
```

A timer rings on the speaker that set it (see "Which speaker asked" above).
Timers set over HTTP without a `speaker` ring on every speaker. Two things are untested on real hardware:
whether the speaker handles "Hey Google, stop" itself for Cast media (if it
pauses playback locally, the alarm treats a pause as silenced), and how
reliably the speaker hears a command over its own alarm.

### Volume

| Say | Does |
| --- | --- |
| "volume half" / "volume 40 percent" / "set the volume to 4" / "volume max" | set a level |
| "volume up" / "turn it down" / "a bit louder" / "a lot quieter" | step by 10 percent (20 for "a lot") |
| "mute" / "unmute" | mute |
| "what's the volume" / "how loud is it" | report it |

A bare number up to 10 is read on Google's 1–10 scale ("volume 4" is 40
percent); above 10, or with "percent", it is a percentage. The change goes to
the speaker that heard you. It is the speaker's own volume over Cast, so its
spoken replies and alarms follow it. If the speaker cannot be reached you are
told so, rather than the request falling through to the model.

"65%" is a percentage, as is a bare "65 percent" or "to 65 percent". A clip
like that usually means the start of the command was lost after the wake word.
"Volume" may come anywhere in the sentence ("I want the volume at 40 percent").

### Music (Pandora)

The assistant plays your Pandora stations on the speakers. It is the Pandora
client itself: it signs in, downloads each track and casts it to the speaker
that asked, through the same Cast player alarms use. The speakers never talk
to Pandora (they are blocked from the internet anyway); only the Jetson does.

Add your login to `.env`, then recreate the assistant:

```sh
PANDORA_USER=you@example.com
PANDORA_PASSWORD=your-pandora-password
```

```sh
docker compose -f compose.jetson.yml up -d --force-recreate nest-assistant
```

It needs `PLAYER_ENABLED=1` and the Cast setup above. The image must include
`pydora` (in `requirements.txt`), so rebuild it once after pulling this change.

| Say | Does |
| --- | --- |
| "play Pandora" / "play some music" | the last station played on that speaker; the first time, a shuffle of all your stations |
| "play jazz radio" / "switch to Miles Davis" / "put on today's hits" | one of your stations, matched loosely by name |
| "play Archspire" / "play music by Queen" / "play Bohemian Rhapsody by Queen" / "put on smooth jazz" | no station by that name: search Pandora for the artist, song or style, then play your station for it, creating one if needed |
| "create a station for Archspire" / "make an Archspire station" | create it; it starts playing unless music already is |
| "add Megadeth to this station" / "add Megadeth to jazz radio" | add another artist or song to a station's mix |
| "delete this station" / "delete the jazz station" | delete it from your account |
| "shuffle my stations" | Pandora's shuffle of all of them |
| "next" / "skip this song" | the next track |
| "pause" / "resume" | pause and continue |
| "stop the music" / "stop" | end it ("stop" alone means the music unless an alarm is ringing) |
| "what's playing" / "what song is this" / "who sings this" | the song, artist and station |
| "thumbs up" / "I like this song" | rate it up |
| "thumbs down" / "I don't like this song" | rate it down; Pandora won't play it on that station again, and it skips |
| "what stations do I have" | list them |

**Starting from nothing.** A new Pandora account has no stations, so start
with "play" and an artist, a song or a style. Only "play", "put on" and
"listen to" search Pandora; "start" and "switch to" only pick from your
stations, so "start a timer" can never become a station. A match must be
close to what was said (speech recognition writing "arch spire" still finds
Archspire), otherwise you hear "I couldn't find ... on Pandora". "Play a game",
"play trivia" and similar go to the assistant. A song seeds a station of
similar music: Pandora radio cannot play one chosen song on demand, and the
seed song is not guaranteed to come first.

**Sharing the speaker.** The wake word pauses the music, the same way it
silences an alarm, so the question can be heard. It resumes once the reply
has been spoken (`MUSIC_RESUME_GUARD`, default 0.7 s after it), or after
`MUSIC_HOLD_SECONDS` (60) if no reply arrives. While music is playing, replies
to that speaker are not streamed sentence by sentence (later sentences would
go out over Cast and replace the music), so long answers take longer to begin.
An alarm or announcement takes the speaker over; the song resumes where it
was when it ends. Pausing with the speaker's own touch control is respected.

**Audio.** Tracks are Pandora's 64 kbit/s AAC, copied into `.m4a` without
re-encoding. A Pandora subscriber can set `PANDORA_AUDIO=mp3` for the 128
kbit/s MP3. A track the speaker refuses is retried once converted to MP3, and
skipped after that. Tracks live in `data/tts/music-*` only while queued or
playing. Free accounts get Pandora's audio ads and its skip limits.

**What it relies on.** Pandora has no public API for this. It uses the
unofficial partner API that the open-source clients pianobar and pydora use,
with the Android app keys published for them (overridable with
`PANDORA_PARTNER_USER`, `PANDORA_PARTNER_PASSWORD`, `PANDORA_DEVICE`,
`PANDORA_DECRYPTION_KEY`, `PANDORA_ENCRYPTION_KEY`). That is against Pandora's
terms of use, and it can stop working when Pandora changes something. Pandora
only works from a US connection.

**Logs.** `docker compose -f compose.jetson.yml logs -f nest-assistant | grep -E 'music|pandora'`
shows `pandora_signed_in`, `music_play`, `music_track` per song,
`music_interrupted` when an alarm takes over, and `pandora_failed` with the
reason when Pandora refuses or can't be reached.

| Setting | Default | Meaning |
| --- | --- | --- |
| `PANDORA_TIMEOUT` | 15 | seconds per request to Pandora and per track download |
| `PANDORA_API_HOST` | `tuner.pandora.com/services/json/` | the partner API endpoint |

### Your own music (DLNA)

Music files on a DLNA media server on your LAN play the same way, with the
same pausing, resuming and "what's playing". The Jetson reads the server's
catalogue, downloads each track and casts it (FLAC and other formats are
converted to MP3; MP3 and AAC are copied as they are). Point it at the
server's description document in `config/settings.env` (it applies within seconds):

```sh
DLNA_URL=http://<server>:8200/rootDesc.xml      # MiniDLNA; e.g. a GL.iNet router's
```

Files are found by their **tags** (title, artist, album, track number), not
their folder names, so tag them. The catalogue is read at start-up and every
`LIBRARY_REFRESH_HOURS` (6), kept in `data/library.json`, and re-read on
"refresh my music library" (after you add files).
Each request to the server waits at most `DLNA_TIMEOUT` (15) seconds.

| Say | Does |
| --- | --- |
| "play I will survive by Cake" | that song, then more by the artist |
| "play the album Fashion Nugget" / "play Fashion Nugget" | the album in track order, then stop |
| "play some Cake" / "play music by Cake" / "play Cake" | the artist's songs, shuffled |
| "shuffle my music" / "play my library" | everything, shuffled |
| "refresh my music library" | re-read the server now |
| "how many songs do I have" | songs, artists and albums |

**Library or Pandora.** Without a suffix, "play …" looks in your library
first; a bare name is tried as an artist, then an album, then a song. If
nothing in the library is close, it goes on to your Pandora stations and
Pandora search. End the request with **"from my library"** (or "from
library", "from my music") or **"on Pandora"** to use only that one:
"play Cake on Pandora", "play jazz from my library". Thumbs up/down and the
station commands are Pandora only. Without a Pandora login, "play some
music" shuffles the library.

### The news

"Play the news" plays the newest episode of a news podcast, through the same
player as music: the Jetson fetches the feed and downloads the episode, then
casts it, so the speakers never reach the internet themselves.

| Say | Plays |
| --- | --- |
| "play the news" / "what's the news" / "give me the headlines" / "play NPR" | NPR News Now (about five minutes, updated hourly) |
| "play the BBC news" / "play BBC" / "play the World Service news" | the BBC Global News Podcast (about 25 minutes, twice a day) |
| "play all the news" / "give me a news roundup" | each feed in turn |

Next, pause, resume, stop and "what's playing" work as for music ("This is NPR
News Now: 3am ET, published ten minutes ago."), and the news pauses while you
talk. It needs `PLAYER_ENABLED=1`. Questions about the news, like "what's the
news about the Seahawks", go to the assistant (and its `news_search` with
Brave).

The feeds are set by `NEWS_FEEDS`, `name=url` pairs, comma separated, with the
first as the default for "play the news". The name is what you say ("play the
NPR news"). Empty turns the news off.

```sh
NEWS_FEEDS=npr=https://feeds.npr.org/500005/podcast.xml,bbc=https://podcasts.files.bbci.co.uk/p02nq0gn.rss
```

The BBC no longer publishes its two-minute news summary as a podcast; the
Global News Podcast is its current news feed. Any podcast feed works, so a
shorter bulletin can replace it.
Fetching a feed waits at most `NEWS_TIMEOUT` (8) seconds.

### Time and date

| Say | Answer |
| --- | --- |
| "what time is it" / "what's the time" / "do you have the time" / "time" | "It's four oh five in the afternoon." |
| "what's the date" / "what day is it" / "what's today's date" | "Today is Sunday, December thirteenth." |
| "what year is it" / "what month is it" | "It's twenty twenty six." / "It's December." |

These are answered from the Jetson's clock (`app/clock.py`), not the model.
Compose mounts the host's `/etc/localtime`, so the answer is in the Jetson's
time zone. Check it with `timedatectl` on the host, or set one explicitly in
`config/settings.env` (then `up -d`):

```sh
TZ=America/Los_Angeles
```

Common mishearings ("what's time is it") count too. Other time questions, such
as "what time is it in Tokyo", go to the model. It has no clock of its own, so
each question is sent with the local date and time after it. The note is not
kept in the conversation history.

### Which voice is answering

Skill replies and alarms are spoken in the model's own voice, shifted
by `SKILL_PITCH` semitones (default 3 higher). So you can tell by ear whether a
command was understood as a command or went to the model. The speed is
unchanged: ffmpeg resamples the speech to shift it, then restores the tempo.
If the shift fails, the unshifted speech is played and `pitch_shift_failed` is
logged.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SKILL_PITCH` | `3` | semitones; positive is higher, negative lower, `0` turns it off. Beyond about ±5 it starts to sound processed |
| `SKILL_VOICE` | the default voice | a different Piper voice for skills instead (combines with the pitch), such as `en_US-lessac-medium` or `en_GB-northern_english_male-medium` |

Piper names can be written in any case
(`EN_US-lessac-medium` works). To use another voice, fetch it with the TTS
models (only missing files are downloaded). The download reads `PIPER_VOICE`,
`SKILL_VOICE` and `PIPER_EXTRA_VOICES` from `config/settings.env`, or from
the environment, as here:

```sh
docker run --rm -v "$PWD:/repo" localhost/local-nest-mini:jetson \
  fast-tts-python -I /repo/host/download-fast-tts.py
# or: docker run --rm -e SKILL_VOICE=en_US-lessac-medium -v "$PWD:/repo" ...
```

A Piper `SKILL_VOICE` is fetched along with `PIPER_VOICE`.
`PIPER_EXTRA_VOICES` (comma list, empty by default) chooses extra Piper voices
to fetch. If a voice's files are missing, Piper uses the voice it started
with, and the log shows a `piper_voice_missing` event naming the voice to
download. The task's `tts` engine in the monitor names the voice used.

### Weather

`app/weather.py` answers weather questions from
[Open-Meteo](https://open-meteo.com), which needs no account or API key. Set
where the speakers are in `config/settings.env`:

```sh
WEATHER_LOCATION=Springfield, Illinois   # a town; "town, state" or "town, country" picks the right one
# or, instead, coordinates:
# WEATHER_LATITUDE=39.80
# WEATHER_LONGITUDE=-89.64
```

| Say | Answer |
| --- | --- |
| "what's the weather" / "how's the weather" / "weather" | now, then today's high, low and chance of rain |
| "what's the weather right now" / "what's it like outside" | now only |
| "what's the weather tomorrow" / "tomorrow's forecast" / "on Saturday" / "this weekend" / "this week" / "tonight" | that day or those days |
| "will it rain tomorrow" / "is it going to snow this weekend" / "do I need an umbrella" | yes, maybe or probably not, with the chance |
| "is it raining" / "is it snowing" | what's falling now |
| "when will it stop raining" / "when will the rain let up" / "how long will it keep raining" | when it should stop, and start again if that's soon ("The rain should let up around three o'clock in the afternoon. It should start again around seven o'clock in the evening.") |
| "when will it start raining" / "when is the rain coming" / "when will it snow" | when it should start, within the next week |
| "what's the hourly forecast" / "…hour by hour" / "…for tomorrow" / "…this afternoon" / "…tonight" | temperature and sky every two or three hours ("At noon, forty six and cloudy. At three in the afternoon, …"), with the chance of rain when it's thirty percent or more |
| "how cold is it outside" / "what's the temperature" / "what's the high tomorrow" / "how warm will it be on Friday" | temperatures |
| any of these with "in Paris" / "for Chicago" | the same for that place |

A sample: "It's forty one degrees and partly cloudy, but it feels like thirty
four. Today's high is fifty and the low thirty two, and a forty percent chance
of rain."

- **Units.** Fahrenheit (and mph for the "windy" threshold) when the location
  is in the United States, Celsius elsewhere. With coordinates there is no
  country, so it's Celsius; set `WEATHER_UNITS=fahrenheit` or `celsius` to
  choose. Other places are given in your units, too.
- **Network.** This is the one built-in command that needs the internet. It
  sends Open-Meteo the location's coordinates, or the place name to look up,
  and nothing else. The forecast is cached for `WEATHER_CACHE_MINUTES` (10).
  If Open-Meteo can't be reached within `WEATHER_TIMEOUT` seconds (6), the
  speaker says so and the log has `weather_failed`.
- **Forecasts** cover today and the next six days. "Next Saturday" is the
  first Saturday after today.
- **Start and stop times** come from the hourly forecast, so they are to the
  hour and say "around". An hour counts as wet when the model expects 0.1 mm
  or more, or rain in its conditions. Rain lets up once two hours in a row are
  dry; the search for that looks 48 hours ahead.
- **The hourly forecast** for today runs from the next hour to midnight (or
  through the night, late in the evening). For another day it runs from six in
  the morning. At most eight times are read.

### Voice commands (skills)

`app/skills.py` answers whole utterances locally, before the model is asked.
That makes a command instant and deterministic instead of depending on the
model to recognise it. One is built in — "forget this conversation", "start
over", "clear your memory" — which resets the conversation without a model
call.

Matching is strict on purpose: the transcript is lowercased, stripped of
punctuation and leading politeness, then must match a pattern **in full**.
Symbols that carry meaning are kept as words or numbers: `%` becomes "percent",
`½ ¼ ¾` become "half", "quarter" and "three quarters", decimal points stay
("1.5 hours"), and thousands separators go ("1,000"). The transcript is only
ever matched and parsed as text, never passed to a shell. So
"forget this conversation" is a command and "how do I forget a wifi network"
is not.

Add your own in a module and name it in `SKILL_MODULES`:

```python
# mystuff/garage.py
import json, urllib.request
from app import skills

@skills.skill("garage", r"is the garage (door )?(open|closed|shut)", priority=skills.INFO)
def garage(match, text):
    with urllib.request.urlopen("http://127.0.0.1:8080/garage", timeout=3) as reply:
        state = json.load(reply)
    return f"The garage door is {state['door']}."
```

```sh
SKILL_MODULES=mystuff.garage
```

Skills are tried in order of `priority`, lowest first, and the first one
whose pattern matches and that does not decline answers; skills with the same
priority keep the order they were registered in, so import order does not
matter. `app/skills.py` defines the bands the built-in skills use:
`CONVERSATION` (100: forget, compact), `ALARMS` (200: timers, reminders,
stopping an alarm), `FOLLOW_UP` (300: answers to "for how long?"), `INFO`
(400: time, date, command history, help), `MEDIA` (500: music, news),
`VOLUME` (600) and `WEATHER` (700). Give your skill the band it belongs with,
or a band plus a small offset (such as `skills.MEDIA + 15`) to sit between two
built-in skills; without `priority` it gets `CUSTOM` (800) and is tried after
all of them. A broad pattern belongs late, behind the narrow ones it would
swallow. `tests/test_skill_order.py` lists the built-in order.

The handler returns the words to speak, or `None` to decline so the model
answers after all. A handler that raises is logged as `skill_failed` and the
question falls through to the model, so a broken skill cannot break the
speaker.

Commands stay out of the model's conversation history, so they are never
summarised into its long-lived memory. The system prompt tells the model that
commands are handled without it and that it cannot act itself, so it does not
claim to have set a timer. Pass `record=True` to `skills.skill` to add a
skill's exchange to the history anyway.

### Help

"Help" (or "what can you do") gives a short spoken overview: how to talk to
the speaker, which voice means what, and the topics there is help on. "Help
with <topic>" gives the phrases for one topic and what they do.

| Topic | Also understood as |
| --- | --- |
| timers and reminders | timer, reminder, alarm |
| volume | sound, mute |
| the time and date | time, date, clock |
| the news (listed once `PLAYER_ENABLED=1`, unless `NEWS_FEEDS` is empty) | news, headlines, npr, bbc |
| the weather (listed once `WEATHER_LOCATION` or `WEATHER_LATITUDE` is set) | forecast, weather forecast, rain, temperature |
| your command history | command history, recent commands, my commands |
| music (listed once `PANDORA_USER` or `DLNA_URL` is set) | pandora, radio, songs, stations, library, my music |
| the conversation memory | memory, conversation, context, history, compact, summary |
| forgetting everything (not listed in the overview) | forget, reset, clear, wipe, start over, new conversation |
| asking questions | the assistant, questions, voices |

Also: "help volume", "help me with the volume", "how do I use timers", "tell
me about the volume commands". Help for anything that is not a topic, such as
"help me write a poem", goes to the model.

Help treats forgetting as the last resort, because it erases the assistant's
memory for good. The memory topic leads with compacting, which makes room
without losing what matters. It then warns that forgetting can't be undone and
points to "help with forget". That topic explains what is erased (the
conversation, the summary and the saved copy) and suggests compacting instead.
The overview does not mention forgetting at all.

The topics are written by hand in `app/help_topics.py`, for listening rather
than reading. A test checks that every phrase help suggests really is a
command. A skill module of your own can add a topic:

```python
from app import help_topics
help_topics.add("garage", "the garage", "Ask is the garage door open.",
                aliases=("garage door", "door"))
```

### Command history

Each command that did something is kept in a separate log instead: timers,
reminders, stopping and cancelling, volume, forget and compact. Questions such
as "what time is it" or "how big is the context" are not logged. The log is
held in memory only. It never reaches the model, and a restart clears it.

| Say | Answer |
| --- | --- |
| "what was my last command" | the newest one |
| "what were my last three commands", "my last few commands" | the newest N, newest first |
| "what commands did I run in the last five minutes", "show me the commands from the last hour" | everything in that window |
| "command history", "what were my last commands", "list my commands" | the last five |

Each entry is read as how long ago it ran and what it did ("Two minutes ago,
volume fifty percent."). If the command's reply was only "Okay.", what you said
is read instead. At most ten are spoken.

"What do you remember" also says how many commands ran in the last hour.

```sh
curl -s localhost:8099/commands | jq             # all, oldest first, with time, words heard, reply, speaker
curl -s 'localhost:8099/commands?minutes=5' | jq # or ?last=3
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `COMMAND_LOG_SIZE` | 100 | most entries kept |
| `COMMAND_LOG_HOURS` | 24 | entries older than this are dropped |

Loaded skills are listed at start-up and by `curl -s localhost:8099/memory | jq .skills`.
Each use logs `skill_handled`.

Skills run before the model and cannot see conversation context. For anything
needing understanding — "what about tomorrow?" — use the model's tool calling
(`app/web_tools.py`) instead, at the cost of a round trip.

A skill that needs to speak later, as timers do, uses the Cast path
(`skills.announce`), because voice turns are strictly request/response.

### Conversation memory

`app/conversation.py` keeps the dialogue so follow-up questions work, which costs
prefill on every turn. These settings control it, all in `config/settings.env` and live except `HISTORY_FILE`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `HISTORY_LIMIT` | 50 | messages (25 exchanges) before trimming |
| `HISTORY_KEEP` | 8 | messages kept when a trim happens |
| `HISTORY_IDLE_SECONDS` | 900 | silence after which the conversation is put away; 0 disables |
| `HISTORY_IDLE_ACTION` | `compact` | `compact`: fold the whole conversation into the summary, which carries over; `forget`: delete it and the summary |
| `HISTORY_SUMMARY` | 1 | summarise what is trimmed instead of discarding it |
| `HISTORY_FILE` | `/data/conversation.json` | where the conversation is saved after every change, so it survives restarts; `off` keeps it in memory only |

When the limit is reached the oldest messages are **summarised**, not thrown
away: a background call asks the model to condense them into at most five
sentences, which then rides along as a short system message. Durable facts and
unresolved requests survive; greetings and closed questions do not.

The summary call runs off the voice path, after the reply has gone to
text-to-speech, so it does not delay an answer. With
`OLLAMA_NUM_PARALLEL=1` it could still collide with a question asked
immediately afterwards; the roughly 2.5 s of speech synthesis usually covers
it. If a summary fails or is already running, the oldest messages are simply
dropped, so a voice turn is never blocked by it. Set `HISTORY_SUMMARY=0` for
plain truncation.

An idle conversation is summarised the same way. If a question arrives before
the idle watcher has folded it in, the old exchanges are set aside at once and
summarised in the background; the new question starts straight away with the
previous summary, and the new summary replaces it when it is ready. If that
summary fails, the set-aside exchanges go back into the history.

Trimming happens in chunks rather than one message at a time, and that matters
more than the limit itself. Ollama caches the prompt prefix, so an
append-only history costs almost nothing per turn. A rolling window changes the
*first* message on every turn, voids the cache, and forces a full reprocess —
about 4 s per turn at the Xavier's ~390 tok/s once the window is full.
Dropping back to `HISTORY_KEEP` pays that cost once every few turns instead.

The idle step matters just as much for a voice assistant, where questions
hours apart are not one conversation. With the default `compact`, a background
check (every 30 s) folds an idle conversation into the summary. The next
question then starts with a short history, so it is fast, but earlier facts
are still available in the summary. If the model is unreachable then, the
history is kept and the check retries five minutes later. The summary itself
is never dropped for idleness; only "forget" (or `HISTORY_IDLE_ACTION=forget`)
removes it. A summary that keeps growing is rewritten to at most five sentences
each time, so it stays short.

The conversation and summary are saved to `HISTORY_FILE` (mode 0600, under
`data/`, which git ignores) and restored at start-up, so recreating
`nest-assistant` no longer loses them. "Forget" and `/reset` empty the file too.

Inspect or clear it by voice:

| Say | Does |
| --- | --- |
| "compact", "compact (the) conversation / context / memory / history (now)" | compacts now: folds all but the last four exchanges into the summary, or everything if there are no more than that, and says how many |
| "forget / clear / reset / wipe (this, our, the, your) conversation, chat, memory, context or history", "start over", "start again", "new conversation" | **the last resort**: erases everything, including the summary and the saved copy; cannot be undone |
| "how big is the context", "what's the context length", "how much context is left", "how many messages are in the context", "context size" | the size in tokens, what it holds (instructions, summary, exchanges), the share of the model's window, and how many exchanges remain before the next compaction |
| "what do you remember", "read me the summary", "what's in your memory", "what's your summary" | reads the stored compaction summary word for word, and says how many exchanges came after it |
| "summarize the conversation / context (so far)", "give me a summary of our conversation" | has the model write a summary of everything now, without storing it; what is remembered does not change |

"Compact" keeps the gist; "forget" keeps nothing.

Or over HTTP:

```sh
curl -s localhost:8099/memory | jq            # messages, summary, settings, tokens, context_window
curl -s localhost:8099/context | jq '.sent[] | {kind, role, content}'   # what the model is sent, in order
curl -s -X POST localhost:53412/api/context/compact   # same as "compact the conversation"
curl -s -X POST localhost:53412/api/context/reset     # same as "forget this conversation"
curl -s localhost:8099/reset -X POST -d '{}'  # forget everything
```

The token count is the next request's prompt: system prompt, summary and
history. It starts as an estimate of four characters per token. Once the model
reports usage for a request, it is calibrated from that, and the reply then
says "about" instead of "roughly". The window is the loaded model's
`context_length` from Ollama's `/api/ps`, or `LLM_CONTEXT_WINDOW` if set. Watch
it: when the history outgrows the window, Ollama silently drops the oldest
messages. If that happens, lower `HISTORY_LIMIT` or
raise `OLLAMA_CONTEXT_LENGTH`.

A question that no skill matched logs `skill_none` with the text as the
skills saw it. If a command you expected to work went to the model instead,
look there first: the wording may need adding to a pattern.

```sh
docker compose -f compose.jetson.yml logs --since 30m nest-assistant | grep '"skill_none"'
```

Each compaction logs `history_compacted` with how many messages were dropped
and whether a summary was produced; failures log `history_compact_failed`.

Tell the model to answer in one or two sentences — fewer tokens is the largest
single speed lever, since both LLM and TTS cost scale with reply length.

## Troubleshooting

### The Nest says "can't connect to the internet"

Proxy logs show `tls_rejected` with `certificate unknown` for
`connectivitycheck.gstatic.com`.

Almost always **the speaker has no clock** — see
[prerequisite 4](#4-serve-ntp-from-the-jetson). Check `uptime` in
`eureka_info`: a recent reboot plus blocked NTP means no valid time, so every
certificate is outside its validity window.

Before blaming the certificate, confirm it actually changed. Dump the leaf from
a known-good proxy and the failing one and diff them:

```sh
dump() { openssl s_client -connect "$1" -servername connectivitycheck.gstatic.com </dev/null 2>/dev/null | openssl x509 -noout -text; }
```

If only serial, validity dates and signature differ, the certificate is not the
variable. The full chain needs `-showcerts` or
`sed -n '/Certificate chain/,/^---/p'`; grepping for `subject=`/`issuer=` shows
only the leaf. A correct chain has four entries, with `EM OV TLS CA - G3C`
issued by `AAA Certificate Services` first (the `--emudhra-old` ordering).

Other causes, in order of likelihood:

- **`nest-proxy` is not running.** Without a template it never starts. Use the
  capture profile.
- **The proxy is on `127.0.0.1`.** `sudo ss -ltnp | grep 18445` must show
  `0.0.0.0`. Rebuild if `start-proxy.sh` predates `PROXY_LISTEN_HOST`.
- **Traffic is not arriving.** `sudo iptables -t nat -L PREROUTING -v -n` —
  the REDIRECT packet counters must climb. If they stay at zero, DNS is
  pointing somewhere else.

### The Nest says "there was a glitch, try again in a few seconds"

Different failure, and a sign the certificate path now works. The speaker is
reaching the proxy but cannot complete its control plane. Look for
`tls_rejected` with `unknown ca` on hosts other than the Assistant:

```sh
docker compose -f compose.jetson.yml logs --tail 120 nest-proxy-capture | grep '"kind"' | grep -v generate_204
```

`play.googleapis.com` and `homeplatformmesh-pa.googleapis.com` pin their
certificates. They need to be in `PASSTHROUGH_HOSTS` with
`ALLOW_GOOGLE_UPSTREAM=1`. Any other host that fails the same way goes in the
same list.

A tight loop of `generate_204` every ~3 s with nothing else is the same
symptom: the speaker is stuck re-checking connectivity instead of proceeding.

### A speaker worked, then stopped after a reboot

Its control-plane state did not survive the power cycle. See
[Pinned control-plane hosts and reboots](#pinned-control-plane-hosts-and-reboots).
Recovery without touching the other speakers is the `init` profile under
[Onboarding an additional speaker](#onboarding-an-additional-speaker).

### `/announce` plays nothing

Work along the chain, watching the proxy filtered to that speaker:

```sh
docker compose -f compose.jetson.yml logs -f nest-proxy | grep '"kind"' | grep "$NEST_IP"
```

- **The response says `Cast device not found` or times out** — the Jetson
  cannot reach the speaker on port 8009. Check `curl -s http://<ip>:8008/setup/eureka_info`.
- **`local_cast_error`** — `data/cast/` is missing the SDK; run
  `host/setup-cast.sh`.
- **The receiver loads but no `tts_served`** — the speaker cannot fetch
  `PUBLIC_BASE_URL`. Check it is the `https://www.gstatic.com/tts` form.
- **An `upstream_blocked` line for `clients3.google.com/cast/chromecast/device/app`**
  — the speaker wants the receiver app's registration before launching it.
  That is the same pattern as the base config: capture it once and serve it
  locally.

### Which speaker made that request?

Proxy log lines carry a `client` field. Filter on the speaker's address:

```sh
docker compose -f compose.jetson.yml logs nest-proxy | grep '"kind"' | grep "$NEST_IP"
```

### `/health` returns 503

Expected until the template exists. `curl -s localhost:8099/health | jq .checks`
should show everything `true` except `native_template`. Anything else `false`
is a real problem. Without `-v` or `-w '%{http_code}'`, curl prints the body and
hides the status, which makes a 503 look like success.

### Every upload to port 8099 takes exactly 1 s longer than it should

curl sends `Expect: 100-continue` for bodies over 1 KB and waits one second for
a reply. The assistant uses Python's HTTP/1.0 server, which never sends one.
Add `-H 'Expect:'` to upload tests. `nest-s3` uses urllib and is unaffected, so
this never shows up in real voice turns.

### Every command takes about 12 seconds

The speaker never ends a turn on its own: `nest-s3` tells it to stop recording
once it has heard `S3_ENDPOINT_SILENCE` (1.8 s) without speech, and gives up at
`S3_MAX_UTTERANCE` (12 s). `"decision": "max_length"` in the `s3_endpoint` log
lines means it never heard that silence:

```sh
docker compose -f compose.jetson.yml logs --since 30m nest-s3 | grep '"s3_endpoint"'
```

Replay the saved turns to see why (the five newest, or name a flow's file):

```sh
docker compose -f compose.jetson.yml exec nest-s3 python -m app.endpoint_report
docker compose -f compose.jetson.yml exec nest-s3 python -m app.endpoint_report \
  /data/streams/<flow>-req.bin
```

Each 100 ms is drawn as `#` (speech), `+` (above the threshold, but too short
to count) or `.` (quiet). A frame is speech when it is `S3_SPEECH_MARGIN_DB`
(12) above the turn's quietest tenth, and within `S3_SPEECH_BELOW_PEAK_DB` (18)
of your loudest 200 ms, and it is part of at least 200 ms of such sound.
Background noise, such as a TV or a fan, should fall below that second
threshold. If `#` runs on after you stopped talking, the noise is close to
your voice's level: lower `S3_SPEECH_BELOW_PEAK_DB`, or speak closer to the
speaker.

### Transcription is slow

Check `nest-stt` logged `whisper-server ready and warm` and that
`nest-assistant` is not logging `whisper_server_failed`; while `nest-stt` is
down, every request falls back to the slower CPU `whisper-cli`. Confirm
`WHISPER_SERVER_URL` is set.

`tegrastats` shows GR3D load during a request. Also check `sudo nvpmodel -q`
reports mode 0; `jetson_clocks` resets on reboot.

### "WARNING: The NVIDIA Driver was not detected"

A false alarm on Jetson. NVIDIA's banner script looks for `nvidia-smi` and
`/proc/driver/nvidia`, which Tegra does not have. The real check is
`ggml_cuda_init: found 1 CUDA devices` and `Device 0: Xavier, compute
capability 7.2` in the `nest-stt` log. Every service prints the banner because
they share the base image, including ones with no GPU access.

### Ollama reports no models

`curl -s localhost:11434/api/tags` returns `{"models":[]}`. The systemd unit is
running as an account whose `~/.ollama` is empty. Find them with
`sudo du -sh /usr/share/ollama/.ollama/models ~/.ollama/models`, then fix
`User=`/`HOME=` in the unit, or set `OLLAMA_MODELS` to the right path.

A 404 from the LLM means Ollama answered but does not have that model — it is
not a networking problem. With host networking, `127.0.0.1` inside a container
is the Jetson, unlike Docker Desktop on macOS.

### The monitor is unreachable from another machine

Confirm it is listening: the `nest-assistant` log says
`monitor listening on 0.0.0.0:53412` and `sudo ss -ltnp` agrees. If curl reaches
it but a browser does not, it is the browser: macOS Local Network permission
(System Settings → Privacy & Security → Local Network) or an automatic upgrade
to `https://`, which the monitor does not serve.

### Speech models fail to load

`Piper voice ... missing` (or `is not installed`) means the default voice's
`.onnx` or `.onnx.json` file isn't in `models/fast-tts`. Re-run the TTS model
download from the repo root.

### Everything mounts empty

`compose.jetson.yml` resolves `./data`, `./models` and `./.env` relative to the
compose file, not your working directory. Run from the repo root and keep those
directories inside the checkout, or symlink them in. Check with:

```sh
docker compose -f compose.jetson.yml config | grep -A1 'source:'
```
