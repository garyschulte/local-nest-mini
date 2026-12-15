# syntax=docker/dockerfile:1.7

FROM docker.io/library/python:3.12-slim-bookworm AS whisper-build

ARG WHISPER_COMMIT=231638a0717b7822784297e5980965ffcec05810

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates cmake g++ git make \
 && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/ggml-org/whisper.cpp /src \
 && git -C /src checkout "$WHISPER_COMMIT"

RUN cmake -S /src -B /src/build -G "Unix Makefiles" \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF \
      -DWHISPER_BUILD_TESTS=OFF \
      -DWHISPER_BUILD_EXAMPLES=ON \
      -DGGML_NATIVE=OFF \
      -DGGML_AVX2=ON \
      -DGGML_FMA=ON \
      -DGGML_F16C=ON \
 && cmake --build /src/build --target whisper-cli -j "$(nproc)"

FROM whisper-build AS whisper-vulkan-build

ARG VULKAN_HEADERS_COMMIT=b5c8f996196ba4aa6d8f97e52b5d3b6e70f7e4e2

RUN apt-get update \
 && apt-get install -y --no-install-recommends libvulkan-dev glslc spirv-headers \
 && rm -rf /var/lib/apt/lists/*

# Bookworm's packaged headers predate extensions used by this whisper.cpp pin.
RUN git init /vulkan-headers \
 && git -C /vulkan-headers fetch --depth=1 https://github.com/KhronosGroup/Vulkan-Headers "$VULKAN_HEADERS_COMMIT" \
 && git -C /vulkan-headers checkout --detach FETCH_HEAD \
 && cmake -S /src -B /src/build -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR=/vulkan-headers/include \
 && cmake --build /src/build --target whisper-cli -j "$(nproc)"


FROM docker.io/library/python:3.12-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/app \
    HF_HOME=/app/.cache/huggingface \
    PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg libgomp1 git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY requirements-fast-tts.txt /app/requirements-fast-tts.txt
RUN python -m venv /opt/fast-tts \
 && /opt/fast-tts/bin/pip install --no-cache-dir -r /app/requirements-fast-tts.txt

COPY --from=whisper-build /src/build/bin/whisper-cli /usr/local/bin/whisper-cli

RUN mkdir -p /app/models/stt /app/.cache

# Models and owned-device captures are mounted by local-infra Compose.

COPY app /app/app
COPY nest_relay.py /app/nest_relay.py
COPY start-proxy.sh /app/start-proxy.sh
RUN chmod 0755 /app/start-proxy.sh \
 && python -m compileall -q /app/app

RUN mkdir -p /data/streams /data/tts /data/logs

EXPOSE 8099
CMD ["python", "-m", "app.server"]

FROM runtime AS runtime-vulkan
RUN apt-get update \
 && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers \
 && rm -rf /var/lib/apt/lists/*
COPY --from=whisper-vulkan-build /src/build/bin/whisper-cli /usr/local/bin/whisper-vulkan
ENV WHISPER_GPU_BIN=/usr/local/bin/whisper-vulkan
