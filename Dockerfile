# syntax=docker/dockerfile:1.7
# CPU image:  docker build -t yuuzu-rag:cpu .
# Local ONNX: docker build --build-arg CARGO_FEATURES=local-models -t yuuzu-rag:local .
# CUDA:       see the yuuzu-rag-gpu service in docker-compose.yml for the CUDA 13 runtime image.
ARG BUILDER_IMAGE=rust:1-slim-bookworm
ARG RUNTIME_IMAGE=debian:bookworm-slim

FROM ${BUILDER_IMAGE} AS builder
ARG CARGO_FEATURES=""
ARG ORT_CUDA_VERSION="13"
ENV CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:${PATH} \
    ORT_CUDA_VERSION=${ORT_CUDA_VERSION}
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl gcc g++ make pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN command -v cargo >/dev/null \
    || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
COPY benches ./benches
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked --bin yuuzu-rag ${CARGO_FEATURES:+--features "$CARGO_FEATURES"} \
    && cp target/release/yuuzu-rag /usr/local/bin/yuuzu-rag \
    && mkdir -p /usr/local/lib/yuuzu-ort \
    && find target/release -maxdepth 1 \( -name 'libonnxruntime*.so*' -o -name 'libort*.so*' \) -exec cp -L {} /usr/local/lib/yuuzu-ort/ \;

FROM ${RUNTIME_IMAGE} AS runtime
ARG CARGO_FEATURES=""
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && if [ -n "$CARGO_FEATURES" ]; then apt-get install -y --no-install-recommends libssl3; fi \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --user-group --home-dir /app --create-home yuuzu \
    && mkdir -p /app/models \
    && chown -R yuuzu:yuuzu /app
COPY --from=builder /usr/local/bin/yuuzu-rag /usr/local/bin/yuuzu-rag
COPY --from=builder /usr/local/lib/yuuzu-ort/ /usr/local/bin/
COPY --from=builder /usr/local/lib/yuuzu-ort/ /usr/local/lib/
RUN ldconfig
USER yuuzu
WORKDIR /app
ENV BIND_ADDR=0.0.0.0:8080 \
    RUST_LOG=info
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD ["bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/8080 && printf 'GET /api/v1/health HTTP/1.0\\r\\nHost: localhost\\r\\n\\r\\n' >&3 && head -n1 <&3 | grep -q ' 200 '"]
ENTRYPOINT ["/usr/local/bin/yuuzu-rag"]
