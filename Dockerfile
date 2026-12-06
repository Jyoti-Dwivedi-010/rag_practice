# CPU image for the cloud: small ONNX models, no PyTorch. On the GPU server we run from the venv instead.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HOME=/tmp MODEL_CACHE_DIR=/opt/models MODEL_BACKEND=cpu LLM_MODE=extractive

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the models at build time so the container starts fast and works offline.
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/opt/models'); \
TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/opt/models')" \
 && chmod -R a+rwX /opt/models

COPY app ./app
COPY ui ./ui
COPY prompts ./prompts
COPY scripts/start.sh ./scripts/start.sh
# Hugging Face runs the container as user 1000, so the data folder must be writable by anyone.
RUN mkdir -p /app/data && chmod -R a+rwX /app/data

EXPOSE 7860
CMD ["bash", "scripts/start.sh"]
