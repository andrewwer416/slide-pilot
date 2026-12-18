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
