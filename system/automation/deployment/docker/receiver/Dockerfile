FROM python:3.11-slim-bookworm AS model-builder

RUN python -m pip install --no-cache-dir --upgrade "pip>=26.2,<27" \
    && python -m pip install --no-cache-dir "onnx>=1.16,<2"

COPY ml/raspberry_detection_model/build_shared_onnx_pipeline.py /build/build_shared_onnx_pipeline.py
COPY ml/raspberry_detection_model/artifacts/efficientat_mn10_binary_v2/efficientat_mn10_cry_instance.onnx /build/detector.onnx
COPY ml/raspberry_classification_model/artifacts/efficientat_mn10_type_dbl_tier12_v3/efficientat_mn10_cry_type_dbl_tier12_v3_instance.onnx /build/type-classifier.onnx

RUN python /build/build_shared_onnx_pipeline.py \
    --detector /build/detector.onnx \
    --type-model /build/type-classifier.onnx \
    --output-dir /generated

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ORT_DISABLE_TELEMETRY=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY ml/raspberry_detection_model/raspberry_pi/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade "pip>=26.2,<27" \
    && python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && python -m pip uninstall -y pip setuptools wheel

COPY ml/raspberry_detection_model/raspberry_pi/ /app/ml/raspberry_detection_model/raspberry_pi/
COPY ml/raspberry_classification_model/raspberry_pi/ /app/ml/raspberry_classification_model/raspberry_pi/
COPY --from=model-builder /generated/efficientat_mn10_shared_prefix.onnx \
    /app/ml/raspberry_detection_model/raspberry_pi/efficientat_mn10_shared_prefix.onnx
COPY --from=model-builder /generated/efficientat_mn10_cry_binary_tail.onnx \
    /app/ml/raspberry_detection_model/raspberry_pi/efficientat_mn10_cry_binary_tail.onnx
COPY --from=model-builder /generated/efficientat_mn10_cry_type_tail.onnx \
    /app/ml/raspberry_classification_model/raspberry_pi/efficientat_mn10_cry_type_tail.onnx
COPY ml/raspberry_classification_model/artifacts/efficientat_mn10_type_dbl_tier12_v3/label_map.json \
    /app/ml/raspberry_classification_model/raspberry_pi/cry_type_label_map.json
COPY system/automation/deployment/docker/receiver/type-runtime-config.json \
    /app/ml/raspberry_classification_model/raspberry_pi/runtime_config.json
COPY system/automation/deployment/docker/receiver/type-runtime-config.json \
    /app/ml/raspberry_detection_model/raspberry_pi/runtime_config.json
COPY system/automation/deployment/docker/receiver/entrypoint.sh /usr/local/bin/receiver-entrypoint

RUN test -s /app/ml/raspberry_detection_model/raspberry_pi/efficientat_mn10_shared_prefix.onnx \
    && test -s /app/ml/raspberry_detection_model/raspberry_pi/efficientat_mn10_cry_binary_tail.onnx \
    && test -s /app/ml/raspberry_classification_model/raspberry_pi/efficientat_mn10_cry_type_tail.onnx \
    && test -s /app/ml/raspberry_classification_model/raspberry_pi/cry_type_label_map.json \
    && chmod 0755 /usr/local/bin/receiver-entrypoint \
    && useradd --system --uid 10001 --home-dir /var/lib/cry-monitor crymonitor

USER 10001:10001
WORKDIR /app/ml/raspberry_detection_model/raspberry_pi

ENTRYPOINT ["/usr/local/bin/receiver-entrypoint"]
