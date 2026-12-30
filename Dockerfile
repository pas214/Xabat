# syntax=docker/dockerfile:1

# ---------- Build the Rust binary ----------
FROM rust:1-bookworm AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY main.rs ./
RUN cargo build --release --locked

# ---------- Fetch ONNX Runtime + NudeNet model ----------
FROM debian:bookworm-slim AS assets
ARG ORT_VERSION=1.32.0
ARG NUDENET_WHEEL_URL=https://files.pythonhosted.org/packages/1c/ee/1aa02d44ba958cc77e16ff1e41a0aac5e721037db7bf62b9c9d124917f87/nudenet-3.4.2-py3-none-any.whl
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /assets/lib /assets/models \
    && curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz" -o /tmp/ort.tgz \
    && tar -xzf /tmp/ort.tgz -C /tmp \
    && cp "/tmp/onnxruntime-linux-x64-${ORT_VERSION}/lib/libonnxruntime.so.${ORT_VERSION}" /assets/lib/libonnxruntime.so \
    && curl -fsSL "${NUDENET_WHEEL_URL}" -o /tmp/nudenet.whl \
    && unzip -p /tmp/nudenet.whl nudenet/320n.onnx > /assets/models/320n.onnx \
    && test -s /assets/lib/libonnxruntime.so \
    && test -s /assets/models/320n.onnx \
    && rm -rf /tmp/*

# ---------- Runtime image ----------
FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/lib /app/models /data

COPY --from=builder /app/target/release/xabat /app/xabat
COPY --from=assets /assets/lib/libonnxruntime.so /app/lib/libonnxruntime.so
COPY --from=assets /assets/models/320n.onnx /app/models/320n.onnx

ENV PORT=10000 \
    DB_PATH=/data/reports.db \
    NUDENET_MODEL_PATH=/app/models/320n.onnx \
    ORT_DYLIB_PATH=/app/lib/libonnxruntime.so \
    RUST_LOG=info

EXPOSE 10000
CMD ["/app/xabat"]
