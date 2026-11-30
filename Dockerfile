FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# تحميل موديل التجويد وقت البناء، علشان السيرفر يصحى أسرع
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('HisnLabs/tajweed-v2', allow_patterns=['*.py','*.json','onnx/*','assets/*'], local_dir='/model')"

COPY . .
ENV MODEL_DIR=/model
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}
