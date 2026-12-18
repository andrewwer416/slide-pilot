# Slide Pilot

Find the slide with Nemotron. Test what Inkling 2 Mini can read from the overview, the original render or the overview plus a crop. Compare the evidence in [a real preview report](sample-report.html). This preview uses local OCR and keyword search only.

This is a single-user test harness for **trusted decks**. It includes a command line, two sample presentations, inspectable HTML and JSON reports and an optional Open WebUI adapter. Bring your own running model endpoints. No GPU is required on the client. No model weights, paid services, Docling, MCP server or vector database are required for the client.

## Launch Open WebUI on Linux with an existing Slide Pilot image

With Docker Compose v2, a built Slide Pilot image and a configured `.env` including `PILOT_KEY`, run this from the project folder.

```bash
sh launch-web.sh
```

Open **[http://127.0.0.1:3030](http://127.0.0.1:3030)** on the Docker host. On first use, create the local Open WebUI admin account. The launcher connects Open WebUI to Slide Pilot automatically. The account password is separate from `PILOT_KEY`. Older ports 8787 and 8788 may still serve the API or the original test page.

1. Select **slide-pilot** and send **List decks** to see the files, slide counts and search mode. This works without a chat model call.
2. With the two samples, expect seven slides. Ask **At Canyon depot, where does Saffron route a label mismatch?** Look for Juniper and a citation to routing.pptx slide 2.
3. To test vision without search, ask **Describe slide 2 in routing.pptx**. Use a filename from the list when testing your own slides.

Place trusted `.pptx` or `.pdf` files directly in `decks/` and rerun `sh launch-web.sh` after changes. This indexes the files under `data/openwebui/` and leaves the CLI index intact. With an empty folder, the launcher uses an existing non-sample CLI index if available, otherwise the bundled samples. Open WebUI attachments do not populate this index. If you see **Keyword search only**, check the embedding settings below and restart with the decks present. You can still ask about specific slide numbers.

The launcher uses the existing `localhost/slide-pilot:latest` image without rebuilding it. Set `SLIDE_PILOT_IMAGE` in `.env` for a different local tag. It pulls the official `ghcr.io/open-webui/open-webui:v0.13.4-slim` image on first use if needed. For an offline install, place a Docker archive of that tag named `slide-pilot-openwebui-amd64.tar.gz` beside the launcher before starting, or set `OPENWEBUI_IMAGE` to your local mirror tag.

Use `sh launch-web.sh logs` for diagnostics and `sh launch-web.sh stop` to stop both services. Accounts and chats persist in a Docker volume. Everyone who can use the model shares access to all indexed slides.

### Internal HTTPS model gateways

For the Linux WebUI launcher, copy the **model gateway's issuing CA bundle** to `certs/model-ca.pem`. Include any necessary intermediate CA certificates in PEM format. Keep all private keys out of this folder. The launcher mounts the folder read-only into Slide Pilot. The pip build certificate and the runtime CA are independent.

```bash
mkdir -p certs
cp /path/to/model-gateway-ca.pem certs/model-ca.pem
sh launch-web.sh check
sh launch-web.sh
```

Use the HTTPS hostname on the gateway certificate. Set `EMBED_BASE` and `CHAT_BASE` to the OpenAI-compatible API bases, including any gateway prefix and `/v1` where applicable. Complete endpoint URLs ending in `/embeddings` or `/chat/completions` also work. Set `EMBED_MODEL` and `CHAT_MODEL` to the served IDs. Enter raw bearer tokens in `EMBED_KEY` and `CHAT_KEY`. If one token authorizes both endpoints on the same gateway, set `EMBED_USE_CHAT_KEY=1` to use `CHAT_KEY` for both. `PILOT_KEY` is a separate secret for the local connection between Open WebUI and Slide Pilot.

The check makes two real requests from a temporary Slide Pilot container using a short test string and a generated blue square. It does not read decks, change the index, or print keys, URLs or response bodies. Expect **EMBED OK** and **CHAT OK**. This verifies the request formats and responses. Test visual accuracy separately with a known slide. On TLS failures check the issuer, intermediate chain, certificate hostname and read permissions. HTTP 401 or 403 points to credentials or access, 404 to the API prefix or model, and 400 or 422 to model or input compatibility. The client verifies certificates and hostnames, and it refuses redirects. Rerun the launcher after changing credentials or trust.

### When chat works and embeddings return 401

Run `sh launch-web.sh check`. It compares the effective API prefixes and Bearer tokens inside the container, without printing either secret. The normal configuration uses one gateway base ending in `/v1` for both models. The client sends text to [the embedding route](https://docs.nvidia.com/nim/nemo-retriever/embedding/latest/use-the-api-openai.html) at `/v1/embeddings` and image questions to `/v1/chat/completions`. The earlier log label `POST /embeddings` showed only the suffix appended to the base.

- If the tokens differ or the embedding key is missing and both calls should use the same key, set `EMBED_USE_CHAT_KEY=1` in `.env`. This overrides `EMBED_KEY` and refuses to forward `CHAT_KEY` across schemes, hosts or ports. Leave it at 0 for separate credentials.
- If the tokens match and only embeddings return 401, confirm the embedding route, token permissions and exact served model ID with the gateway owner. A 401 alone cannot identify the correct path.
- If the gateway publishes a custom route, set `EMBED_URL` to the complete approved URL. This overrides `EMBED_BASE` and sends the embedding request to that URL without adding a suffix. The gateway must accept the embedding request and return a vector in `data[0].embedding`. A normal chat reply cannot be used as an embedding.

Run `sh launch-web.sh check` again after edits. Once both pass, run `sh launch-web.sh` to rebuild the hybrid index for files in `decks/`.

### Open WebUI network isolation

`sh launch-web.sh privacy` verifies the running Open WebUI container has only loopback, checks offline and telemetry settings, and reads the browser content policy from its local HTTP response. The launcher also runs this check on startup.

Open WebUI uses [Docker's isolated network mode](https://docs.docker.com/engine/network/drivers/none/). A pair of Unix sockets in a dedicated volume carry the browser connection and the authenticated Slide Pilot connection. The UI container has no external network interface or model gateway credentials. The browser policy limits requests to the app and local resources. OpenTelemetry, version checks, automatic downloads, web search, community sharing and admin analytics are disabled. Online integrations and remote media are unavailable in this configuration. The UI stores chats locally. Its generated session key persists in the data volume, and the first upgrade may require signing in again.

Slide Pilot retains host networking to send OCR text, questions and selected slide images to the configured model services. Data handling at those services is separate. Docker may contact the registry to obtain the image on first use. Use the offline image option above to avoid that pull.

### Open WebUI from a different computer

By default the UI listens on `127.0.0.1:3030`. For an encrypted connection, keep that default, run `ssh -N -L 3030:127.0.0.1:3030 user@docker-host` on your browser computer and open [http://127.0.0.1:3030](http://127.0.0.1:3030) while SSH is running.

For direct IPv4 access on a trusted network, create your admin account first. Run `ip -br -4 addr show up` on the Docker host. Choose the LAN address reachable from the browser, omitting the `/prefix`. Replace the example address below with that address.

```bash
SLIDE_UI_HOST=192.168.1.50 sh launch-web.sh
```

Open the URL printed by the launcher, for example `http://192.168.1.50:3030/`. To keep the setting across restarts, put `SLIDE_UI_HOST=192.168.1.50` in `.env` with your address. The UI listens on that one address. The Slide Pilot API stays on loopback. The default ports are configurable with `SLIDE_UI_PORT` (3030) and `SLIDE_API_PORT` (8789).

Direct access uses plain HTTP. Keep it off the public internet and limit incoming TCP 3030 to trusted clients. For troubleshooting, run `curl --noproxy '*' http://192.168.1.50:3030/health` on the server with your address. If it returns `{"status":true}` locally but times out from the browser computer, check routing and firewall rules between the machines or use the SSH option with the default listener.

## Linux quick start

Unzip and enter the project folder. Use Docker Engine or Podman. The portable x86-64 bundle includes a Linux image. The smaller source archive builds the image over the network. The launcher loads or builds it once and prefers an existing local image tagged `localhost/slide-pilot:latest`. Set `ENGINE=podman` to select Podman explicitly.

### RHEL 9 base image and private RPM repositories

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

### Optional private pip index or CA bundle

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

### 1. Check rendering with no model calls

```bash
sh pilot.sh index examples --lexical
sh pilot.sh check --lexical
sh pilot.sh ask "At Canyon depot, where does Saffron route a label mismatch?" --lexical --top 1 --preview
```

Expect seven visible slides and two passing retrieval checks. Open the newest HTML in **data/reports/** on the host. The first hit should be routing.pptx slide 2. The detail should show the red arrow going from Saffron to Juniper. If rendering differs, check the fonts. The launcher creates a placeholder `.env` if it is missing.

### 2. Connect the two servers

Edit `.env`. If you skipped step 1, copy `.env.example` first. Keep secrets out of the source and reports. Use simple unquoted values for the container environment file. Supply only servers allowed to receive this data.

| Setting | What to enter |
|---|---|
| EMBED_BASE and CHAT_BASE | Each server's OpenAI-compatible base including `/v1`. The Linux launcher uses host networking, so loopback refers to the host |
| EMBED_MODEL and CHAT_MODEL | The exact aliases served by Nemotron 8B Embed and Inkling 2 Mini. The example values are placeholders |
| EMBED_KEY and CHAT_KEY | Optional separate Bearer credentials |
| EMBED_STYLE | `prefix` for a plain embeddings server needing client-supplied query and passage prefixes, `server` for raw text, or `nim` for NVIDIA NIM input_type and modality fields |
| IMAGE_EMBED | Leave at 0 initially. Change to 1 only with a compatible multimodal NVIDIA NIM and `EMBED_STYLE=nim` |
| INDEX_TAG | Bump after changing embedding weights or templates under the same alias. Reindex after changes |
| MAX_TOKENS and TIMEOUT | Maximum chat output tokens and HTTP timeout per network operation in seconds |
| PILOT_KEY | Separate secret for the optional chat adapter. No default key |

If available, inspect each server's `GET /v1/models` for aliases. Nemotron must accept `POST /v1/embeddings` and Inkling must accept PNG data URLs in OpenAI-style `image_url` blocks at `POST /v1/chat/completions`. The client requests float embeddings and accepts float arrays or base64 little-endian float32. Each vector is normalized locally. The optional image path follows [NVIDIA's NIM API](https://docs.nvidia.com/nim/nemo-retriever/embedding/latest/use-the-api-openai.html). A text-only endpoint still supports the full Inkling visual reading test.

### 3. Test the actual models

```bash
sh pilot.sh index examples
sh pilot.sh check
sh pilot.sh ask "At Canyon depot, where does Saffron route a label mismatch?" --top 1
```

The model-backed index reuses the rendered slides and OCR. The check sends three search queries to Nemotron and three chat requests to Inkling. It scores retrieval, tests two pinned images with reversed arrows, then shows the combined answer. The final check looks for both citations. Verify the arrow directions yourself using the [answer key](EVALUATION.md). Extra prose may fail a strict pinned answer check. JSON and HTML reports contain the timings, ranks, citations, model-reported usage when available and the images sent to Inkling. The HTML embeds those images directly. Container paths under `/pilot/data` map to `./data`.

### 4. Try the PowerPoint that was difficult

Put a copy in `decks/`. Indexing publishes a **replacement** snapshot of the specified file or directory. Put all desired decks in that directory. Use one writer at a time. This example assumes the file is named network.pptx and the answer is on slide 12. Substitute your own question and numbers.

```bash
sh pilot.sh index decks
sh pilot.sh search "Where does the retry arrow from gateway A terminate?"
sh pilot.sh ask "Where does the retry arrow from gateway A terminate?" --preview
sh pilot.sh ask "Where does the retry arrow from gateway A terminate?"
```

To isolate visual comprehension, bypass retrieval and change one input at a time.

```bash
sh pilot.sh ask "Where does the retry arrow from gateway A terminate?" --deck network.pptx --slides 12 --mode overview
sh pilot.sh ask "Where does the retry arrow from gateway A terminate?" --deck network.pptx --slides 12 --mode full
sh pilot.sh ask "Where does the retry arrow from gateway A terminate?" --deck network.pptx --slides 12 --mode detail
sh pilot.sh ask "Where does the retry arrow from gateway A terminate?" --deck network.pptx --slides 12 --box 0.25,0.1,0.94,0.8
```

- **overview** sends one image per slide up to 1,200 pixels on the long edge.
- **full** sends one image per slide up to 2,400 pixels. A server may resize it internally.
- **detail**, the default, adds one crop per slide up to 1,600 pixels when question terms match OCR boxes. It favors body labels over titles. Without a match it sends just the overview. Use `--box left,top,right,bottom` for a manual rectangle in fractions of the image from the upper left. The same box applies to every chosen slide.
- **--preview** saves prepared images without calling Inkling. Nemotron is still used unless you also select `--lexical` or pin a slide. **--top 1** limits evidence to the first match. **--slides 2,3** pins two explicit slide numbers. Supply an exact filename with `--deck` for multiple decks. The CLI requires the flag. In Open WebUI you can type “slide 2 in flows.pptx”.
- **--lexical** bypasses Nemotron. A lexical index needs this flag for unpinned searches. Rerun index without it before using the hybrid API. An Inkling-only pinned test works on a lexical index.

## Windows or macOS with Docker Desktop

Use Linux containers. From the extracted folder, copy `.env.example` to `.env`, create `data` and `decks` directories, and set the model addresses to `http://host.docker.internal:PORT/v1` if served by the host. Check server reachability from Docker. Use the CPU architecture matching the container. For ARM machines prefer building from source.

```powershell
docker load -i slide-pilot-amd64.tar.gz
docker compose run --rm pilot index examples
docker compose run --rm pilot check
docker compose run --rm pilot ask "At Canyon depot, where does Saffron route a label mismatch?" --top 1
```

For the source archive, use `docker compose build pilot` in place of docker load. Replace `sh pilot.sh` in the Linux examples with `docker compose run --rm pilot`. The Desktop route is included for convenience and has not been run on those platforms.

## Native Python alternative

Use Python 3.10–3.12 with SQLite FTS5, LibreOffice Impress and Tesseract with English language data. Set SOFFICE and TESSERACT to absolute executable paths if missing from PATH. OCR_LANG defaults to eng. Install additional trained data for other languages. A one-page-per-slide PDF exported from PowerPoint skips LibreOffice and often improves fidelity. PDF page numbers become the citation numbers. The `index --no-ocr` option skips Tesseract and disables automatic OCR crops.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python slides.py index examples --lexical
.venv/bin/python slides.py check --lexical
```

Copy and configure the environment file, then substitute `.venv/bin/python slides.py` for `sh pilot.sh`. The Python dependencies in the source archive are ranges. Use the prebuilt container for the tested runtime.

## Connect a separately managed Open WebUI

Set PILOT_KEY to a long random secret and publish a hybrid index. On Linux run `sh pilot.sh serve`. On Docker Desktop run `docker compose run --rm --service-ports pilot serve --host 0.0.0.0`. The Desktop port maps to host loopback. In Open WebUI add an [OpenAI-compatible connection](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible/) with a reachable base ending in `/v1`, PILOT_KEY, and model `slide-pilot`. A local process can use `http://127.0.0.1:8787/v1`. Open WebUI in a separate container needs a reachable private host or service address. Keep access limited to authorized machines. Do not index these decks twice.

The adapter implements model discovery and text chat completions with JSON or buffered SSE. It uses the last user text only and supplies citations with filename, original visible slide number and revision. It does not accept deck uploads, resolve follow-ups, enforce document-specific permissions or run an MCP server. CLI reports are saved for CLI requests only.

## Limits and troubleshooting

- The supported inputs are .pptx and .pdf in one directory level. Layout comes from the rendered slide. Search uses PDF text and Tesseract boxes. Animations, notes, macros and editable chart values are outside this pilot. PPTX hidden slides are skipped and an unexpected page count stops the import. Inspect a render against PowerPoint before trusting it.
- **Docling is optional.** The [PowerPoint backend](https://github.com/docling-project/docling/blob/main/docling/backend/mspowerpoint_backend.py) can add structure and chart data if those prove important. This pilot uses composed slide images to preserve visual relationships.
- Text retrieval combines SQLite BM25 and normalized Nemotron similarities by reciprocal rank fusion, optionally adding an image channel. Vectors and renders persist, while the small lexical table is built in memory per request. Exact vector scans and sequential embedding requests favor a small pilot. No score implies guaranteed support. Citation checks catch missing and out-of-range IDs but cannot prove that an answer is true.
- On HTTP 400/422 check model IDs, embedding prefix mode, vision template and image limit. Try a pinned slide with `--mode overview`. This sends one image. Raise MAX_TOKENS for truncated replies. An incompatible embedding configuration requires reindexing. Set RENDER_TAG to a fresh string after changing fonts or rendering software.
- Use a trusted test corpus. The Linux launcher has host networking. Import in a separate isolated environment for untrusted Office files. Text and optionally images go to Nemotron, selected images and questions go to Inkling. Cached text, vectors, renders and reports remain in data even after replacing a snapshot. Protect this directory and the environment file. A shared API key grants access to all indexed slides.
- To refresh the Linux image explicitly, run `docker load -i slide-pilot-amd64.tar.gz` or rebuild from the source directory with `docker build -t localhost/slide-pilot:latest .`. For rootless Podman use the corresponding podman commands. The launcher expects a writeable data folder.
- Run the integration tests with `docker run --rm --network=none --entrypoint python localhost/slide-pilot -m unittest discover -s tests -v`. Model responses in these tests are **simulated** on loopback. They verify the request and response formats, OCR, cache reuse, hidden slides, citations, output reports and API behavior. Actual model quality must be measured on the target machine.
