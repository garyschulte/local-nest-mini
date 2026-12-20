#!/bin/sh
# Resident whisper.cpp server for nest-assistant (WHISPER_SERVER_URL).
# It loads STT_MODEL once and runs one warm-up transcription, so real requests
# don't pay for CUDA/cuBLAS start-up (about 4 s per process on a Xavier).
host=${STT_SERVER_HOST:-127.0.0.1}
port=${STT_SERVER_PORT:-8178}
url="http://$host:$port"

whisper-server --host "$host" --port "$port" -m "${STT_MODEL:-/app/models/stt/futo-base.en.bin}" -t "${STT_THREADS:-4}" -nt &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null' INT TERM

i=0
until curl -fsS -o /dev/null "$url/health" 2>/dev/null; do
  if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid"
    exit $?
  fi
  i=$((i + 1))
  if [ "$i" -ge 120 ]; then
    echo "whisper-server did not become ready" >&2
    kill -TERM "$pid"
    exit 1
  fi
  sleep 1
done

if curl -fsS -o /dev/null -F file=@/opt/whisper/jfk.wav -F audio_ctx=614 \
     -F response_format=json "$url/inference"; then
  echo "whisper-server ready and warm on $url"
else
  echo "whisper-server warm-up request failed; continuing" >&2
fi
wait "$pid"
