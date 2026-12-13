# Corpus-agnostic Linux CPU image for rag_and_chatbot
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0

# Minimal OS dependencies (TLS roots for Hugging Face & HTTPS LLM endpoints)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first, then remaining Python dependencies for optimal layer caching
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy application code (no corpora, configs, or model weights baked in)
COPY launch.py download_models.py /app/
COPY launcher/ /app/launcher/
COPY chatbot/ /app/chatbot/
COPY extraction/ /app/extraction/
COPY evaluator/ /app/evaluator/

RUN mkdir -p /data/docs /data/dbs /data/hf_cache

# Intentionally do NOT set ENV HF_HOME here so a user's saved profile.hf_cache_dir
# is not shadowed while an explicit HF_HOME=... runtime override still wins.
EXPOSE 7860

ENTRYPOINT ["python", "launch.py"]
