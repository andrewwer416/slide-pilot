ARG SLIDE_PILOT_BASE_IMAGE=python:3.11-slim
FROM ${SLIDE_PILOT_BASE_IMAGE}
USER 0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
COPY docker/system.sh /tmp/slide-system.sh
ARG REQUIRE_REDHAT_REPO=0
RUN --mount=type=secret,id=redhat_repo,target=/etc/yum.repos.d/redhat.repo sh /tmp/slide-system.sh
# RHEL 9's default system interpreter can be Python 3.9.
RUN python3.11 -m venv /opt/slide-pilot
ENV PATH="/opt/slide-pilot/bin:${PATH}"
WORKDIR /pilot
COPY requirements.txt ./
COPY requirements-vision.txt ./
RUN cat requirements-vision.txt >> requirements.txt
COPY docker/install.py /tmp/install.py
# Separate the public, private-index and custom-CA pip cache entries.
ARG REQUIRE_PIP_CONFIG=0
ARG REQUIRE_PIP_CA=0
RUN --mount=type=secret,id=pip_config --mount=type=secret,id=pip_ca python /tmp/install.py
COPY *.py ./
COPY layout_review/ layout_review/
COPY photo_review/ photo_review/
COPY endpoint_review/ endpoint_review/
COPY stroke_review/ stroke_review/
COPY ownership_review/ ownership_review/
COPY local_review/ local_review/
COPY transfer_review/ transfer_review/
COPY examples/ examples/
COPY tests/ tests/
COPY dist/slide_pilot_demo_data.json dist/
RUN mkdir -p /pilot/data && chown 10001 /pilot/data
USER 10001
RUN python -c 'from visual_index import require_visual_index; require_visual_index(building=True)'
ENTRYPOINT ["python", "slides.py"]
CMD ["--help"]
