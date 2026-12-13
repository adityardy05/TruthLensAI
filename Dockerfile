FROM python:3.11-slim
WORKDIR /app

# pytesseract is a wrapper; install the OCR engine and language data too.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        tesseract-ocr-hin \
        tesseract-ocr-tel \
        tesseract-ocr-tam \
        tesseract-ocr-urd \
        tesseract-ocr-ben \
        tesseract-ocr-mar \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install the CPU-only PyTorch wheel first to avoid downloading CUDA/NVIDIA
# runtime packages into this CPU deployment image.
RUN pip install --no-cache-dir --timeout 300 --retries 5 \
    --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"

# Install the rest of the application dependencies from PyPI. The compatible
# CPU-only torch installation above is already present and satisfies this file.
RUN pip install --no-cache-dir --timeout 300 --retries 5 -r requirements.txt

COPY . .
ENV PYTHONUNBUFFERED=1
EXPOSE 10000
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 1 --timeout 180 backend.app:app"]
