FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && apt-get update && apt-get install -y --no-install-recommends libreoffice-impress tesseract-ocr tesseract-ocr-eng fonts-liberation fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
WORKDIR /pilot
COPY requirements.txt ./
COPY docker/install.py /tmp/install.py
# Separate the public, private-index and custom-CA pip cache entries.
ARG REQUIRE_PIP_CONFIG=0
ARG REQUIRE_PIP_CA=0
RUN --mount=type=secret,id=pip_config --mount=type=secret,id=pip_ca python /tmp/install.py
COPY *.py ./
COPY examples/ examples/
COPY tests/ tests/
RUN mkdir -p /pilot/data && chown 10001 /pilot/data
USER 10001
ENTRYPOINT ["python", "slides.py"]
CMD ["--help"]
