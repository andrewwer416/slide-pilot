# Building the Slide Pilot packaging image

For 4.3 build the upgraded image once on the preparation machine. The default tag is `localhost/slide-pilot:visual-v1`. A build verifies RapidOCR, its local model and the English Tesseract verifier before finishing. Earlier images can still run basic extraction but can lack the new caption and endpoint analysis. For a custom image, keep your build process and export `SLIDE_PILOT_IMAGE` with the new image tag for both building and packaging. Set `ENGINE=podman` when using Podman.

```sh
sh pilot.sh build
sh package.sh --sample
```

The build launcher creates a local `.env` if needed. The default packager runs without networking and does not read that file. The optional evaluation commands in `pilot.sh` use the code baked into the image.

## English OCR in custom images

The Python verifier looks for `eng.traineddata` under `/usr/share/tesseract/tessdata` on RHEL 9 and `/usr/share/tesseract-ocr/5/tessdata` on Debian. If your image uses a custom location, set `ENV TESSDATA_PREFIX=/path/to/tessdata` in the image before the verification step. The directory must contain the file directly, and the image user must be able to read it. An export on the host alone does not configure a Docker build.

If the check reports a missing model, install `tesseract-langpack-eng` on RHEL or `tesseract-ocr-eng` on Debian. If it reports an import failure, check that the Python interpreter running the build check has the dependencies from `requirements-vision.txt`. The system Tesseract command and the Python binding can use different data directories.

## RHEL 9 base image and private RPM repositories

Set both variables in your shell. Use a local tag for your approved RHEL 9 image if you want to keep the registry name out of commands or build logs. Supply a readable, nonempty repo file outside the checkout. The launcher builds the image from source even if a prebuilt archive is present when you run the explicit build command.

```bash
export SLIDE_PILOT_BASE_IMAGE=localhost/my-approved-base:9
export SLIDE_PILOT_REDHAT_REPO=/absolute/path/to/redhat.repo
# If pip needs a private index or CA, export the pip variables below before building.
sh pilot.sh build --no-cache
sh pilot.sh index examples --lexical
sh pilot.sh check --lexical
```

With Podman, add `--pull-never` after `--no-cache` to require a locally loaded base image. With Docker Compose v2, create `.env` from `.env.example` if absent and use the same exports. Add only the overrides you need.

```bash
docker compose -f compose.yaml -f compose.rhel.yaml build --no-cache pilot
# With both the private pip configuration and its CA
docker compose -f compose.yaml -f compose.rhel.yaml -f compose.pip.yaml -f compose.ca.yaml build --no-cache pilot
```

The build mounts the supplied file at `/etc/yum.repos.d/redhat.repo` during system package installation. DNF or microDNF uses only that file's enabled repositories, with plugins disabled to prevent subscription services from regenerating the file. The override does not persist in the running image. A missing repository or failed install stops the build. Rebuild with `--no-cache` when the repo file changes.

The base needs a shell, standard utilities, DNF or microDNF, and the trust material referenced by your repo file. The enabled repositories must supply Python 3.11 and pip, LibreOffice Impress, Tesseract with English data, Liberation Sans and DejaVu Sans plus dependencies. Check [the RPM names](docker/system.sh) against your BaseOS and AppStream mirrors. The public UBI subset may lack packages. An RPM repository CA or client key must already be accessible to the base image at the configured path. The later pip secrets apply only to Python package installation. Leave both RHEL variables unset to keep the default Debian build.

## Optional private pip index or CA bundle

If pip needs a custom certificate authority, export the absolute path of your PEM trust bundle **in the shell** before building. Keep the files outside the checkout. For a private index such as Artifactory, optionally export the path of its pip.conf too. Either setting works independently.

```bash
export SLIDE_PILOT_PIP_CA=/srv/private/package-ca.pem
# Optional for a private index
# export SLIDE_PILOT_PIP_CONFIG=/srv/private/pip.conf
sh pilot.sh build --no-cache
```

The explicit build command bypasses prebuilt images. Ordinary launcher commands reuse an existing image. If none exists, supplying a build secret selects a source build over the bundled archive.

With Docker Compose v2 and BuildKit, create `.env` from `.env.example` if needed. Use the same exports and choose the matching overrides.

```bash
# CA bundle only
docker compose -f compose.yaml -f compose.ca.yaml build --no-cache pilot

# Both files
docker compose -f compose.yaml -f compose.pip.yaml -f compose.ca.yaml build --no-cache pilot
```

For pip.conf alone use only the `compose.pip.yaml` override. Normal run commands need no overrides. Rebuild with `--no-cache` after changing a secret because [Docker caches builds independently of secret contents](https://docs.docker.com/build/cache/invalidation/#build-secrets).

The builder mounts [secrets](https://docs.docker.com/build/building/secrets/) only during pip installation, sets [PIP_CERT](https://pip.pypa.io/en/stable/topics/https-certificates/) and PIP_CONFIG_FILE for that process, and suppresses private pip output. Supply a bundle that covers every package host, including public roots if needed. Keep certificate contents and credentials out of build arguments and .env. The CA setting applies only to pip. Docker registry pulls, Debian package downloads and model endpoints have separate trust settings.
