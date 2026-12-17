# local-nest-mini

Google Nest speakers answered by a local NVIDIA Jetson instead of Google.
Nothing is forwarded to Google: speech recognition, the language model and
speech run on the Jetson (tested on an AGX Xavier 32 GB with Nest Audio
speakers, JetPack 5 / CUDA 11.4).

**[docs/jetson.md](docs/jetson.md)** covers setup, the host prerequisites
that live outside this repo (router DNS, `iptables`, NTP, Ollama), running,
capturing the reply template, and troubleshooting.
**[docs/nest-audio-offline.md](docs/nest-audio-offline.md)** covers what a
Nest Audio needs in order to boot with nothing forwarded to Google.

```
Nest speaker
  │  router DNS points Google's hostnames at the Jetson; iptables redirects
  │  the speaker's 443/80 to the proxy
  ▼
mitmproxy + nest_relay.py   local token and connectivity replies, other Google traffic blocked
  │  assistant-s3-pa.googleapis.com
  ▼
app/s3_server.py            mic audio in, end of speech detected, native reply out
  │
  ▼
app/server.py               Whisper STT → app/processor.py (LLM, skills) → Piper TTS
```

`Containerfile.jetson` builds the image and `compose.jetson.yml` runs it:
`nest-stt` (resident GPU whisper-server), `nest-assistant` (pipeline and
monitor), `nest-s3` (the speaker's voice endpoint) and `nest-proxy`.

Settings: secrets and settings read once at start-up live in `.env`, applied
with `docker compose -f compose.jetson.yml up -d`. Most tuning settings, and
the system prompt (`config/system-prompt.md`), can change while the stack runs,
in `config/` (see
[Changing settings while it runs](docs/jetson.md#changing-settings-while-it-runs)).

Tests run in the image:

```sh
docker run --rm -v "$PWD":/src -w /src localhost/local-nest-mini:jetson \
  python3 -m unittest discover -s tests
```

The monitor is at `http://<jetson>:53412`.

The monitor’s **Test** button creates a browser test pipeline. Click the microphone
to record, then stop to transcribe and generate a reply. At the final step,
choose **Cast to Nest** or **Play** in the browser. Microphone recording requires
localhost or HTTPS; recordings stop automatically after 60 seconds.
Each pipeline step shows its elapsed time, updating while it runs.

The monitor's **Stop assistant** button keeps network interception running and
immediately answers each new Nest voice request with an empty native reply,
without STT, LLM generation or TTS. **Resume assistant** restores normal replies.
This mode is shared by all monitor tabs and survives service restarts. It does
not clear conversation history or affect browser test pipelines. **Pause updates**
only pauses the monitor display.

Follow-up turns without a fresh “Hey Google” are disabled. The local S3 endpoint
returns the empty native reply as soon as query audio arrives without preceding
hotword audio, while the upload is still open. Such turns skip speech detection,
STT, LLM generation, TTS and Cast. Start each new request with “Hey Google”.

The processor sends the transcript and the system prompt
(`config/system-prompt.md`) to the configured API, then passes the assistant's reply to local TTS
and the selected playback transport. All Nest, HTTP and browser test requests
share one conversation, retaining the latest 50 user/assistant messages (25 full
exchanges). Older messages are dropped as new ones arrive; each API request
includes at most 50 conversation messages plus the system instructions. Concurrent
turns are processed in order. History is saved to `data/conversation.json`
and survives restarts (`HISTORY_FILE=off` keeps it in memory only). Failed requests and spoken error messages are not saved in history. STT
and TTS remain local; transcripts go to your configured LLM provider. If generation
fails, the reply becomes “Sorry, I couldn't generate an answer. The error was: …”
with the error message, and continues through TTS and playback.

`LLM_API=auto` (default) uses `/responses` on `api.openai.com` and
`/chat/completions` on other hosts. Set `LLM_API=responses` or
`LLM_API=chat_completions` to override this for another provider. OpenAI's
`gpt-6.1-sol` rejects function tools with reasoning on Chat Completions, so it
uses Responses. Responses requests set `store=false` and carry reasoning and
tool output items through each tool round within the response. Final text and
sentence streaming use the same history and playback paths with either API.

### Web search

The model can look things up through function tools. Ollama is only told that
a `web_search` tool exists; when the model calls it, the assistant makes the
request with the key from `.env` and returns the results. The key never
reaches the model, and only the search query leaves the house.

**Brave Search** (recommended for voice): set `BRAVE_API_KEY` in `.env`. The
model gets up to three tools (`app/brave.py`), and no page is ever fetched:

| Tool | Brave endpoint | Returns |
| --- | --- | --- |
| `web_search` | LLM Context | the passages of the top pages most relevant to the query, within `BRAVE_CONTEXT_TOKENS`. If the plan lacks LLM Context (or `BRAVE_CONTEXT=0`), plain web search: titles, links and snippets |
| `news_search` | News | recent articles with their age and source, from the past week (past month if that finds nothing) |
| `local_search` (opt-in) | Place Search | businesses near the speaker: address, phone, rating, today's hours, and whether it is open now (worked out here, in the place's time zone, since the model doesn't know the time) |

`local_search` searches around `WEATHER_LOCATION` (or `WEATHER_LATITUDE` and
`WEATHER_LONGITUDE`), so it sends those coordinates to Brave; it is off unless
`BRAVE_LOCAL=1`. Each answer may search at most **two** times in all. A search
the plan or key doesn't include is reported to the model as such, and the log
has a `web_tool` line for each search (without the query).

| Variable | Default | Meaning |
| --- | --- | --- |
| `BRAVE_API_KEY` | | your Brave Search API key; turns Brave on |
| `WEB_SEARCH` | `auto` | `off` turns search off even with a key |
| `WEB_TOOL_CALLS` | 2 | tool calls allowed per answer |
| `WEB_TOOL_ANNOUNCE` | `1` | when the model starts a search, the speaker says so ("Let me look that up.", "Let me check the news.") while it runs; the answer then names its source. Only for streamed replies; `0` turns it off |
| `BRAVE_CONTEXT` | 1 | `web_search` uses LLM Context; 0 for plain web search |
| `BRAVE_CONTEXT_TOKENS` | 1536 | LLM Context budget (1024–32768); more is slower on the Jetson |
| `BRAVE_NEWS` | 1 | offer `news_search` |
| `BRAVE_LOCAL` | 0 | offer `local_search` (sends your coordinates) |
| `BRAVE_LOCAL_RADIUS` | 25000 | metres around home to favour |
| `BRAVE_RESULTS`, `BRAVE_LOCAL_RESULTS` | 5, 5 | pages or places per search |
| `BRAVE_COUNTRY`, `BRAVE_LANGUAGE` | | Brave's `country` and `search_lang`, e.g. `US` and `en` |
| `BRAVE_TIMEOUT` | 8 | seconds |

The model must support tools: `ollama show <model>` lists `tools` under
Capabilities.

Each response has a hard limit on tool calls (`WEB_TOOL_CALLS`), including
failed calls and calls in the same batch. Once exhausted, the model gets
one final request with tool use disabled. The next user message starts a fresh
allowance. Tool results are limited to 16 KB each and stay within the current
response; the shared 50-message history retains user messages and final replies.

Replies always stream: the model's answer is read as it is generated, and each
sentence is spoken as soon as it is complete. The model is instructed to keep answers under about ten seconds unless asked
for an explanation, to put the direct answer first, and to put each sentence on
its own line. Piper stays loaded in a CPU worker across sentences and requests;
each sentence becomes a WAV clip.
Sentence punctuation followed by whitespace also releases the sentence without
waiting for a newline. Any remaining text is flushed when the stream ends.

The first sentence is returned through the normal Nest S3 response. Once its
delivery is acknowledged, later sentences play through Cast in order. The
handoff waits for the first clip's duration plus a short playback guard; this
is an estimate, not a device playback-completion acknowledgement. Each Cast
clip finishes before the next starts. Synthesis runs ahead with bounded queues.
Later sentences go to the Cast player of the speaker that asked. Music on that
speaker stays paused until the last sentence has played, then resumes where it
was. Without Cast (`PLAYER_ENABLED=0`, or the receiver assets from
`host/setup-cast.sh` missing) every sentence goes into the one native reply,
which is then ready only when the model has finished. A skill reply's pitch
shift is applied in the same ffmpeg pass that encodes the native clip.
Interrupting the task stops queued playback, and a new
streaming turn supersedes the previous turn's remaining speech. History saves
the complete final response, and the tool budget still applies to the
whole response. Browser Test pipelines keep their explicit playback controls.

The monitor shows the estimated time from the detected end of speech until the
first native audio is sent. This includes the trailing silence used to confirm
the end of speech. The Nest's buffering and speaker playback start happen after
this measurement.

Research: the [chat streaming API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events)
emits text deltas rather than sentence events.

LLM and local assistant HTTP requests allow five minutes (300 seconds) per
request; `/answer` includes LLM generation and TTS (up to the first audio clip
in streaming mode). Whisper inference also allows five minutes. S3 heartbeats continue during processing, but these timeouts
do not override any deadline enforced by the Nest itself.

Files that only matter for a while are swept every ten minutes: reply audio
after `TTS_KEEP_HOURS` (6), per-turn request captures in `data/streams` after
`CAPTURE_KEEP_DAYS` (7; owned-device captures with a `-resp.bin` are kept),
pipeline history after `HISTORY_KEEP_DAYS` (30), and logs over `LOG_MAX_MB`
(20) are moved to `<name>.1`. `0` turns a rule off.

For offline Cast playback, run `bash host/setup-cast.sh` once on the Jetson to
cache the public receiver SDK, then restart the containers. The proxy serves a local WAV receiver at the Nest's
default receiver URL; other Google requests stay blocked. No receiver assets
are downloaded at runtime.

Speech is **Piper** (`PIPER_VOICE`, default `en_GB-alba-medium`), English only,
in a separate CPU environment inside the image. Download the voices with
`host/download-fast-tts.py` (see [Setup](docs/jetson.md#setup)). The voice
warms up at startup and stays resident across requests. `FAST_TTS_THREADS`, `FAST_TTS_PYTHON`, and
`FAST_TTS_DIR` override the thread count, interpreter, and asset directory.
Requests are serialized; a cancelled request keeps the worker loaded and its
late reply is discarded. Sentence streaming uses the same resident worker.
Runtime inference is offline and uses no GPU. Each TTS task reports the voice
that spoke and its timing. Square-bracket sound tags an LLM may emit
(`[laughter]`) are removed before synthesis.

License: GPL-3.0, see `LICENSE`.
