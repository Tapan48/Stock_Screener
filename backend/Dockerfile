# Production API image. Secrets come from the environment, never from the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv/app
COPY app/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY app/*.py app/demo_instruments.json ./
RUN useradd --system --uid 10001 --home-dir /nonexistent screener \
    && mkdir /data && chown screener /data
USER screener

EXPOSE 8000
# Only Docker networks reach this port, so trust the proxy's X-Forwarded-For for the real client IP.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
