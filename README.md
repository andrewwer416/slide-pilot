# Slide Pilot for Open WebUI

**Folder libraries now include Match RC10 with Slide Pilot 4.3.0rc3.** [Update your existing Pipe](#upgrade-an-existing-folder-pipe) from this checkout using the same package ID.

**[Start with Auto](AUTOMATIC.md)**. The importer recovers small captions and paths on eligible slides. The High reader starts with automatic evidence checks and model-selected zoom. No extra tool installation is required. Reimport the originals when you want to refresh the index. [See the measured gains and remaining errors](AUTOMATIC_RESULTS.md).

Slide Pilot exposes one chat model. High starts each single-slide read with a high-resolution image of the entire page. Low and Medium can answer a text lookup without rendering an image. Search still uses Nemotron text and image embeddings when enabled.

Choose **[folder mode](#large-libraries-on-the-webui-host)** when WebUI can read a private folder and has local PDFium. You can [import the CPU models once](#upgrade-an-existing-folder-pipe) and keep chat updates below 2 MiB. The single-file chat Pipe with the models included is still available (about 28 MiB). For smaller libraries, the [two-Function workflow](#two-function-installation) keeps the library in a disabled Data Function.

Both modes export PowerPoints to PDF during packaging and retain input PDFs as provided. Each visible slide maps to its original slide number and a PDF page. The PDF preserves the drawing used to generate new pixels. Embeddings alone cannot reconstruct a slide. OCR and image embeddings use temporary pixels. No per-slide rasters are retained in new packages.

## Ask a question in your own words

Try **Which vendors offer round-the-clock support?** or **How did West response time change from July to September?** on the [ordinary PowerPoint test decks](tests/ordinary/decks). The two decks repeat titles, include a screenshot and use different rates for the same vendors. For the bundled routing demo, ask **Where does Saffron send a label mismatch at Canyon depot?**

The model decides when to inspect the source. It can search other pages, compare two files, check extracted wording or zoom in on one or two parts of the current slide. For example, it can keep a chart legend and the values together, or read a footnote with the table it qualifies. A complete first read can finish immediately. See the [available tools](#automatic-document-tools), [test results and limitations](MODEL_TOOLS.md) and [evaluation guide](EVALUATION.md).

### Following small connectors

For a difficult diagram the same High reader can [locate subjects and captions](docs/field-subjects.png), [inspect a measured route](docs/field-tool-paths.png) or compare a faint stroke with a local contrast view. It can focus on a picture by location even if OCR missed the name. A route through a crossing still needs verification. See the [original diagram audit](DIAGRAM_AUDIT.md).

For debugging only, `Links: Saffron | Juniper` finds named paths in the packaged index. `Trace: routing.pptx slide 2` reports path coordinates on one selected page. Both bypass the language model. Additional paths recovered during a visual read stay local to that read.

## Upgrade an existing folder Pipe

Both the normal `--folder` build and `--code-only --folder` now include [Slide Pilot Match RC10](webui_match/README.md). For a working folder library, use the current checkout on `main` and the same package ID you used to build the library. Keep a private backup of your Function code and Valve values.

RC10 checks side-by-side captions on a shared color gradient, rereads faint letters at the edges of a crop and checks where thin connectors reach the band. The answer reports when captions were separated. After saving, **Check reader** should say **Slide Pilot Match RC10**. This update uses the existing folder index and Open WebUI container.

```sh
cd ~/slide-pilot
git pull --ff-only origin main
sh package.sh --code-only --folder --id slide_pilot_vision --name "Slide Pilot Vision"
```

Use the ID from your library throughout. For the example above, open `data/packages/slide_pilot_vision_update/`. It contains just two files.

1. **Once per model pack**, use **Admin Panel → Functions → Import** to import `slide_pilot_models_48dc388dd83843e8.json` from that directory. Leave **Slide Pilot Reader Models** disabled with **Global off**. It holds the CPU model data. If the exact ID printed by the build is already installed, skip this step.
2. **For each code update**, open the **existing chat Pipe** in Functions, replace its code with the contents of `slide_pilot_vision_update/slide_pilot_vision.py` (about 1.6 MiB) and save. Keep its ID, name, access list, `LIBRARY_DIR`, model IDs and Valves.
3. Use **High** effort and **Auto** diagram evidence. For vLLM set **`MATCH_PROTOCOL=vllm`**. Glimmer and Inkling are recognized from the model ID. Use `MATCH_READER` only to correct a custom alias.
4. In a new chat as an allowed administrator, send **`Check reader`**. Look for **Slide Pilot Match RC10** and **Verified local model pack**. Then send **`Check reader live`**. This makes one vision test with a generated color swatch using the registered model and authentication. It sends no library text, slide or chat history. Try a named slide in your library, for example `High: In Forest.pptx slide 2, match the trees to their locations`.

**Single-file option.** You can still paste the larger `data/packages/slide_pilot_vision.py` directly into your existing Pipe. It includes the same reader and weights and works without the model pack. Choose this file if the server blocks the JSON import. Both versions use the same Valves and library. Use the top-level chat JSON only for a fresh installation.

For a large library, the diagram reader selects one slide using the index and small previews. Only that slide receives full diagram analysis. A named slide skips previews. The reader verifies PDFs in chunks and reads the selected page from disk. If you saw the old 256 MiB error, update the Pipe using the command above. You can keep the existing PDFs intact.

**Adjust reasoning and tokens in Admin Panel → Functions → your Pipe → Valves.** Saved values survive an upgrade. The following defaults apply to a new folder installation.

| Valve | Default | What it controls |
|---|---|---|
| `HIGH_REASONING_EFFORT` | `xhigh` | Reasoning requested for High, including planning, slide selection, diagram observations and the live check. Choose `Open WebUI` to inherit the model's setting. |
| `VISION_MAX_TOKENS` | `32768` | Completion budget per call, including reasoning. Set `0` to leave `max_tokens` to Open WebUI or the server. |
| `MATCH_INITIAL_TOKENS` | `0` | Start at the full budget. An optional smaller positive value allows one retry at the full budget after truncation. |
| `HIGH_TIMEOUT_SECONDS` | `900` | Time available for a High read, including tool calls and retries. |

For Glimmer 1.5 on vLLM, use `MATCH_PROTOCOL=vllm`. If an earlier build saved `VISION_MAX_TOKENS=0`, set it to `32768` to request that limit explicitly. Choose a value that fits the deployment's context window alongside the prompt and images. A limit is a ceiling. The model can stop sooner. After saving, **Check reader live** and the expanded High diagram answer show the requested settings. [Diagram troubleshooting](webui_match/README.md#reasoning-and-completion-limits) covers Open WebUI overrides and retries.

The code-only build runs offline. It leaves PDFs, indexes and embeddings unchanged. You can skip `webui_library.py` for this update. You can use your existing checkout, packaging image and compatible WebUI container. If the local check lists missing dependencies, the WebUI runtime needs those libraries for Match. Nothing is installed automatically.

For changed decks, continue using the [normal folder workflow](#large-libraries-on-the-webui-host) below and repeat your usual copy step if needed. For split libraries, follow the [two-Function instructions](#two-function-installation).

## Large libraries on the WebUI host

Use this mode if `Check renderer` already returned **Local PDF renderer OK**. Otherwise [check the server](#check-the-actual-webui-server-first) first. You need the existing Slide Pilot packaging image, Python 3.9+ on the host and permission to run Docker or Podman against the WebUI container. No additional service, port or WebUI image rebuild is required.

### 1. Check the existing mounts

Run these commands on the **WebUI host** in your upgraded Slide Pilot project. Substitute your container name and existing Pipe ID throughout. For Podman use `podman ps` and `export ENGINE=podman`.

```sh
docker ps --format '{{.Names}}'
python3 webui_library.py open-webui slide_pilot_vision
```

This check is read-only. It lists container mount destinations, looks for a bind mount covering the prepared folder and checks the index and PDF permissions if available. A host path works in the Pipe only when visible at the configured path **inside the backend**. A volume may be available even if no bind mount covers the project.

### 2. Build the folder on the host

Use your existing packaging image. For a new installation, [build the image](BUILD.md) once. Keep the certificates and embedding settings. Put approved decks in `decks/` and wait for transfers to finish. Keep the same ID to reuse compatible cached OCR and embeddings. For a first test without provider calls, substitute `--sample --folder --id slide_pilot_demo` and use that ID throughout.

```sh
sh package.sh --hybrid --folder --id slide_pilot_vision --name "Slide Pilot Vision"
python3 webui_library.py open-webui slide_pilot_vision
```

This creates `data/packages/slide_pilot_vision_library/` with a compact `library.json` containing titles, text, OCR, page mappings and optional float32 embeddings. Each distinct PDF is stored beside it by content hash. The packager hard-links the cached PDF when possible and streams a copy otherwise. The Pipe does not contain any slide data. Ignore any old `_data.py` or `_data.json` files. Folder mode never opens that Function.

### 3. Choose the storage path

- **The check prints `LIBRARY_DIR`**. Use that exact value if the folder is private and intended for WebUI. No copy is needed. Prefer read-only access for the WebUI process. Only trusted administrators should have write access.
- **No direct access, but an existing private writable data mount**. Use the following command only if the helper lists `/app/backend/data` as writable and your administrator approves storing the library there. Otherwise substitute the appropriate private mount destination. Avoid uploads, web assets and user-writable locations.

```sh
python3 webui_library.py open-webui slide_pilot_vision --copy-to /app/backend/data
```

The explicit copy runs through the selected local container engine and writes only to a dedicated `slide-pilot/slide_pilot_vision_library/` subdirectory. It uses the container's configured account, streams new PDFs, checks each transferred PDF against its hash and replaces the index last. It skips files already present with the expected hash name and size. Use the printed `LIBRARY_DIR`. This requires disk space for a second copy of the prepared library. It leaves the WebUI image, database and startup settings alone.

If neither path is available, the container owner can mount **only the prepared folder** into WebUI read-only, for example `/absolute/host/path/slide_pilot_vision_library:/mnt/slide-pilot:ro`. Mount the directory so atomic index replacements remain visible. Apply the change through the existing deployment process and set `LIBRARY_DIR` to `/mnt/slide-pilot`. Ensure the backend account can traverse the directory and read the files. Check SELinux policy on RHEL if permissions fail. Keep the project, `.env`, certificates and other audiences' libraries private.

### 4. Install the small Pipe once

1. In **Admin Panel → Functions**, back up your existing Pipe privately and replace its code with `data/packages/slide_pilot_vision.py`. For a fresh installation import `data/packages/slide_pilot_vision.json`. The [small update](#upgrade-an-existing-folder-pipe) is available after installation. Keep the old Data Function disabled if present.
2. In the Pipe's administrator **Valves**, set `LIBRARY_DIR` to the printed container path and leave `RENDER_URL` blank. Retain your `VISION_MODEL`, `EMBED_MODEL`, optional `RERANK_MODEL` and `ALLOWED_USERS`. Confirm [private model access](#keep-the-slides-private) before enabling chat.
3. As an approved administrator, run the [reader checks](#upgrade-an-existing-folder-pipe) and send `Check library`. It opens every referenced PDF and renders one small page locally without calling a model. Then try `List decks`, `Search: <slide title>` and a pinned diagram question. Search uses the cached text and vector index. Only visual reads open the selected PDF during ordinary chat.

### Updates and large-file limits

- **Changed decks**. Run the same `--folder` command again. Repeat `--copy-to` only if using a volume copy. The next chat loads the new index. No Function edit or restart is needed. Stop after a failed build and resolve the error before copying.
- **Code changes only**. Run `sh package.sh --code-only --folder --id slide_pilot_vision --name "Slide Pilot Vision"` and replace the Pipe's Python. Always include `--folder` for this mode. To keep subsequent pastes small, use the [compact update files](#upgrade-an-existing-folder-pipe).
- **Storage**. Old PDF revisions are retained for in-flight reads. The active index alone determines which pages the model can request. Protect and account for retired files, caches and backups. Use a separate ID and private folder for each audience. Never edit hard-linked PDFs in place.
- **Resources**. Index memory grows with slide count and vector dimensions. Folder mode avoids decoding the entire PDF collection into WebUI memory. LibreOffice still needs space for the input, export and temporary work, and a complex page can require substantial RAM. The default conversion timeout is 1,800 seconds per deck. For hybrid builds, `PPTX_TIMEOUT_SECONDS` in `.env` overrides it. If conversion fails, supply an approved PDF export instead.

## Check the actual WebUI server first

1. Download [Slide Pilot Renderer Check](dist/slide_pilot_renderer_check.json). In **Admin Panel → Functions**, use **Import JSON**. Review [the source](renderer_check.py), enable the check temporarily and refresh the model picker.
2. As an administrator, start a chat with **Slide Pilot Renderer Check** and send `Check renderer`. It renders a blank PDF page locally. It needs no slides, model connection or Internet access. Disable the check afterward.
3. **Local PDF renderer OK** means the Pipe can use the built-in environment. Leave `RENDER_URL` blank. If unavailable, use the [separate renderer](#separate-renderer) on the packaging machine. No WebUI container change is needed for either path.

The local test passed on the full Open WebUI image available during development and reported unavailable on v0.13.4-slim. Whether PDFium is installed depends on your server image.

## Two-Function installation

The default package stores the source PDFs and index in a disabled Data Filter. This workflow is intended for smaller collections. Use the [folder workflow](#large-libraries-on-the-webui-host) above to avoid uploading data through the browser.

### Upgrading from 2.x

Back up the current Function, configuration and certificates privately. Copy the updated project files into your project, [build the new image](BUILD.md), keep the approved presentations in `decks/` and rerun the original packaging command with the same ID.

```sh
sh package.sh --hybrid --id slide_pilot_vision --name "Slide Pilot Vision"
```

A one-time source rebuild is necessary. Existing 2.x packages do not contain the PDF sources. The packaging job reuses matching cached embeddings. It may call the embedding provider for missing or changed inputs. The legacy `--refresh` command only preserves an older image-based package.

1. Import `data/packages/slide_pilot_vision_data.json` in **Admin Panel → Functions**. Keep it disabled and non-global. Preserve the generated ID. The Pipe looks up this exact data Function after checking the signed-in account.
2. Disable the existing chat Pipe, replace its code with `data/packages/slide_pilot_vision.py` and save. For a fresh installation, import `slide_pilot_vision.json` instead. Keep the Pipe private and confirm `ALLOWED_USERS`, `VISION_MODEL`, `EMBED_MODEL` and any `RERANK_MODEL`.
3. Configure the separate renderer if required. Enable the chat Pipe. As an approved administrator, run `Check renderer` and `Check library` in **Slide Pilot Vision**, then `List decks`. Ask a title question and a diagram question. Expand the effort summary to see **extracted text only** or **render_slide_region**.

For subsequent **code updates**, run `sh package.sh --code-only --id slide_pilot_vision --name "Slide Pilot Vision"` and replace only the chat Pipe's Python. This command makes no model calls and leaves the data Function unchanged.

For **library updates**, rerun the hybrid packaging command. Replace only the existing Data Function's code with the new `slide_pilot_vision_data.py` and keep it disabled. Restart the separate renderer if used so it loads the new data file. The Pipe reads updated data on the next turn. Never reuse the same ID for a different audience.

## Separate renderer

For two-Function installations only. This optional service uses the existing Slide Pilot image on the preparation machine. It loads one trusted `_data.py` file by parsing its data literal. It receives only a source fingerprint, page number, resolution and optional rectangle. The Pipe sends no query, filename, model key or PDF to the renderer. It checks TLS and refuses redirects.

1. Put a certificate chain for the renderer's internal hostname at `certs/renderer.crt` and its matching private key at `certs/renderer.key` on the packaging machine. Use files readable by the account running the container. Keep the key there.
2. Start the service with the same ID. Bind the interface reachable by WebUI and restrict ingress to the WebUI backend. The default is loopback on port 8443. Replace the example IP with the renderer host's private interface address.

```sh
RENDER_BIND=192.0.2.10 RENDER_PORT=8443 sh render.sh slide_pilot_vision
```

3. Leave the service running. The first launch creates `data/renderer/slide_pilot_vision.token`. In the **chat Pipe's administrator Valves**, set `RENDER_URL` to the HTTPS base, for example `https://renderer.example.org:8443`. Set `RENDER_TOKEN` to the private token file's contents without a Bearer prefix. If the backend needs your internal CA, paste the public CA certificate in `RENDER_CA` as PEM. Literal `\n` line breaks also work. Treat Function Valves, exports and backups as sensitive.
4. Send `Check renderer` in the installed chat Pipe. **Separate PDF renderer OK** verifies connectivity, authentication and a real page render. A data mismatch during a visual question means the renderer needs the matching library. Stop the old service and restart the command after updating its data file.

The renderer accepts authenticated HTTPS POSTs to `/check` and `/render`. It serves only indexed pages in its one library and keeps no output images. The token grants access to that library. Use a separate token, service and port for each distinct audience. Keep the server inside your network. There is no need to expose the renderer to users' browsers.


## Choose an effort level

Select **Slide Pilot** alone. Click the [Valves button beside the plus sign](docs/selector.png) in the message box. On first use, click **Default** beside **Effort** to reveal the dropdown. Select a level and click **Save**. Open WebUI remembers the selection for your account. To change it for just one question, begin your message with `Low:`, `Medium:` or `High:`.

![Open WebUI Valves dialog showing the Effort dropdown](docs/effort.png)

| Effort | Good for | Reading budget | Automatic reading |
|---|---|---|---|
| Low | A title or a simple lookup | 30 seconds | First result |
| Medium | A closer read of a single slide | 3 minutes | First result |
| High (default) | Small type, charts, diagrams or uncertain matches | 15 minutes total | Up to three results, one at a time |

High can recheck fine detail on the same slide and try another candidate when the reader reports missing or partial evidence. It keeps an answer with an unrelated caveat. If a later slide fails or times out, it preserves earlier partial findings with their sources. High can recheck a confident matching answer using the paths on that page. Mistakes and early stops can still occur. Pinning one or two slides skips retrieval and keeps the model on those slides at every effort level.

One line shows the current step and total elapsed minutes and seconds. It updates each second, keeps counting across candidates and disappears when the answer arrives. Expand the effort and duration below the answer for retrieval details. Live updates require an Open WebUI event connection.

![Timer during the second candidate in a simulated Open WebUI chat](docs/timer.png)

If the Valves button is missing, check [Allow Chat Controls and Allow Chat Valves](https://docs.openwebui.com/features/authentication-access/rbac/permissions/) with the administrator. The [custom model controls menu and slider](https://docs.openwebui.com/features/models/) require a server-managed provider model. Slide Pilot uses [UserValves](https://docs.openwebui.com/reference/plugins/arguments-and-valves/) so users can share one Pipe and one copy of the slides.

## When the model needs pixels

High renders each PDF-backed candidate it reaches before asking Inkling to answer or move on. This includes automatically ranked slides, single pages selected by document tools and single-slide pins. The first visual request contains one uninterrupted page. A page that turns out to be unrelated still incurs this cost.

Low, Medium and two-page comparisons start with up to 8,000 characters of text and OCR per selected page. In this mode Inkling can answer from the text, request a whole page or choose a region with normalized coordinates and a long edge of 1,024 to 4,800 pixels. The tool binds the source to the selected pages. A region request also includes a full overview. A comparison can request both full pages.

PDFium draws the region directly from the page, preserving vector detail and avoiding a full high-resolution page allocation for a small selection. Each image is limited to approximately 16 megapixels. A low-resolution embedded screenshot and provider-side image scaling can still limit accuracy. Gateways that reject native tool fields can use the validated JSON request fallback. The visual reader receives the question, views and compact page measurements. It does not receive the document planner’s transcript.

### How High decides whether to zoom

High defaults to a full page first. As an approved administrator send `Check vision settings` to verify the saved value. Existing deployments keep their stored page order, byte and time limits. Folder installations expose the High timeout in Valves. A missing visual summary does not block an otherwise valid detail request.

- **Full page first** shows the actual dimensions and encoded image size sent to Open WebUI. High starts at `VISION_MAX_IMAGE_EDGE` and applies the image budget before the request.
- **Tool** entries name individual requests. In Auto, High can inspect text, regions, subjects, paths and strokes. A measured photo layout or certified PowerPoint attachment adds literal label zoom and any available object or endpoint details. A proposed path alone leaves the ordinary tool list intact.
- **Connector check** records the automatic review of a matching question if the model has yet to inspect measured paths and a pass remains. Sending a verification image consumes a pass. The Standard diagram mode leaves the general text and region tools available.
- **Skipped details** means the reader found the subject absent or gave no answer and no request to inspect further. High continues to the next candidate if one is available.
- **Checking requested detail** means High will inspect the requested evidence within the remaining budget. Inkling can request a closer read even when it has no confirmed findings yet.
- **Stopped details** means neither the overview nor the first closer read produced a supported finding. High moves on instead of spending the remaining passes searching that slide.

High stops after a complete answer and any applicable connector check, at the slide limit or at the shared deadline. Retrieval and document tools determine which candidates it reaches. To separate retrieval from reading, pin one slide and compare the page dimensions and result with the unpinned run. Inkling can still give different answers from identical images.

### How a partial answer guides the next view

For matching tasks, High asks Inkling for an **Item** and **Finding** table. Each unresolved item can have its own source coordinates. A later view can change those coordinates, resolve the item or add new items. Slide Pilot gives priority to unresolved items that have had the least close-up coverage. The reader gets the original question and remaining labels. Each slide has its own table. Earlier assignments and private reasoning are excluded from the next request.

The effort summary reports the number of items the model could match out of the items it identified. This count cannot detect an item the model missed completely. The Pipe merges well-formed tables by exact, unique item name and flags contradictory assignments as unresolved. Unstructured answers can still request views, but their individual claims cannot be merged reliably.

A question about one part of a slide can use all its passes there. When a slide-wide question has missing items of unknown location, the reader can request `DETAIL SCAN`. For broad questions, High also checks whether two close-ups and the next proposed crop all miss the same outer 40% of the page. In that case it can inspect that area with the overview in one request. This fallback uses the question wording and the actual positions of earlier close-ups. It does not require a fixed tour of the slide.

### When a larger whole page is rejected

Keep `VISION_MAX_IMAGE_EDGE=4800` for the full resolution range. This shared Valve applies to every PDF render, including the first read, overviews, close-ups and High retries. It controls the maximum long edge of each individual image. Reduce it only for a known provider limit. `VISION_MAX_TOKENS` controls output tokens separately. With `0`, the Pipe omits the token limit for both ordinary reads and Match.

The Pipe measures the combined base64 image data before the High full-page first read and each PDF detail pass, including retries. `HIGH_DETAIL_IMAGE_MIB` defaults to 4 MiB. Text, JSON, text-first initial calls, comparisons and Low or Medium calls are outside this budget. The provider can also enforce other limits. Legacy saved byte limits continue to apply.

When a request exceeds the budget, Slide Pilot first tries to make room for close-ups by shrinking the overview. It scales other images as needed and measures the encoded PNGs again. The summary reports the dimensions sent to WebUI, the combined size and **fitted from** when the original images were larger. Resizing can reduce fine detail. Check the model's answer against the source.

If the provider rejects a 4,800-pixel first image for input size, High can retry that same whole page once at up to 3,200 pixels. Look for **smaller full-page retry**. The next candidate starts at the configured resolution again. Authentication errors, rate limits and content filtering do not trigger this retry.

High can request up to `HIGH_DETAIL_RETRIES` additional visual reads per single slide (default 2, range 0–10). A rejected input can be retried once per pass. All calls count toward the shared time budget and may increase provider usage. A failed closer read preserves partial findings. The renderer is an internal tool of the Pipe. No MCP client or user tool installation is required.

### Check the gateway before increasing limits

An HTTP 400 or 422 alone does not identify a capacity limit. Expand the effort summary and note the UTC time of the rejected detail request. The dimensions and encoded image size describe what the Pipe submitted to WebUI. The final HTTP request can differ. To check [Docker logs](https://docs.docker.com/reference/cli/docker/container/logs/) locally from the updated project directory, run these commands on the authorized Docker host.

```sh
docker ps --format 'table {{.Names}}\t{{.Image}}'
C=open-webui
docker logs --since 30m --tail 5000 --timestamps "$C" 2>&1 | python3 vision_logs.py
```

Substitute each relevant container name for `open-webui`. For Podman, substitute `podman` for `docker`. The [filter](vision_logs.py) prints only UTC timestamps, recognized categories and line counts. It scans the first 64 KiB per line. It does not write logs to disk. Compare the time with the failed attempt and check adjacent seconds for processing delays. A shared server may have unrelated errors. The absence of a match is inconclusive. If Inkling runs elsewhere, its owner needs to check the provider logs for that time. Keep all raw logs, container names and credentials private.

| Log hint | What the operator should check |
|---|---|
| Request size or HTTP 413 | Request body limits at each proxy and gateway |
| Image dimensions or count | The vision service's limits on dimensions, pixel count and number of images |
| Context length | The model's combined input and output budget and saved model parameters |
| Input validation or only HTTP 400 or 422 | The provider's specific validation error before raising any limits |

If the operator exposes a higher-capacity deployment, register it as an approved provider model in Open WebUI and grant the intended users access. Set `HIGH_VISION_MODEL` in the Pipe to that registered ID. High will use it for document planning and slide reading. Low and Medium continue to use `VISION_MODEL`. Check that both deployments are approved to receive the same slide content. Keep the override blank to use the original deployment for all efforts. `Check vision settings` reports which setting is active and inspects saved parameters for the High deployment.

### When Inkling sends invalid render arguments

If Inkling requests `render_slide_region` with invalid arguments, the Pipe discards the entire proposed view and uses a 2,400-pixel whole-page render of the selected slide or pair. The effort summary shows **full-page fallback** and a short reason such as **invalid region bounds**. This also handles multiple calls to the same render tool in one response. High can still request closer views within the original time budget. Unknown tools remain blocked. Slide Pilot never accepts a file path, page number or source override from the render tool.

If you see **Invalid slide render request. Only the selected pages can be inspected.**, update the chat Pipe to 3.1.2 or newer using the [code-only command](#updates-and-large-file-limits). Existing folder libraries need no changes.

### When a close-up cuts off evidence

High asks the reader to follow connections through bends, diagonals, crossings and paths that leave a view and come back. It can request a source region using left, top, right and bottom percentages of the whole slide. Coordinates work in either orientation. The reader sees the original question and visual evidence. Earlier guesses stay out of the prompt.

| Effort summary | What Inkling receives |
|---|---|
| **Continuous region** | One fresh PDF render spanning two areas and the space between them. This works along either axis. High favors continuity when a path was clipped or the larger view can retain both regions' pixel scale before sizing. |
| **Retained** | Two separate close-ups for distant regions plus the original overview. High no longer enlarges the overview solely because a second region was requested. |
| **Whole source page** | One uninterrupted view when the reader asks for `DETAIL PAGE` or a path leaves a crop in an unknown direction. |
| **Full-page trace** | After a close-up, High can return once to the complete page, even if it already read that page at maximum resolution. A request such as “the landing points need a full-page trace” can trigger this pass. The reader gets one image, the previous crop boundaries and any unresolved item names. |
| **Full coverage** | The overview and two overlapping sections spanning the long axis of the page. The central 20% appears in both. The model can ask for these with `DETAIL OVERLAP`. |

A partial answer that identifies unresolved matches can trigger another inspection within the configured time and pass limits. If the path continues outside the actual PDF page, Slide Pilot cannot recover the missing portion.

The first page does not consume a detail pass. A connector check, close-up and full-page trace each use one pass. Set `HIGH_DETAIL_RETRIES=3` to allow all three on the same slide. If the requested view after a close-up would repeat an exhausted set of overlapping views, High can use the trace there too. The same time and image limits apply.

If a provider rejects several images with a generic HTTP 400 or 422 or reports an input limit, High can retry with one PNG. **Overview + close-up** keeps the complete page and the requested close-ups separated by gray gaps. For overlapping sections, the fallback may use the specifically clipped side together with the overview, or one complete page when the location is unclear. High avoids repeating the rejected image count or a larger count for that slide during that review. Authentication, authorization, rate limits and explicit content filtering do not trigger this fallback.

To update a 3.x folder installation, run `sh package.sh --code-only --folder --id slide_pilot_vision --name "Slide Pilot Vision"` using the existing ID. Replace only the chat Pipe code and keep your current Valves. The existing library, mounted files and embeddings stay in place.


## Automatic document tools

Ask a normal question such as “How does the handoff change between Design.pptx and Operations.pdf?” Naming two files reserves candidates for each. The model can inspect either file, then hand the reader one page from each for a comparison. A supported comparison must cite both. You can also pin a pair directly with “Compare Design.pptx slide 4 with Operations.pdf page 7.”

The Function includes the following read-only tools, their argument schemas and [instructions for the model](pipe.py). Open WebUI needs no separate tool installation or MCP server. The model chooses from the tools available for the current page and reading mode.

| Model tool | What Inkling can do |
|---|---|
| `find_files` | Locate files by name or topic. An empty query lists up to 25 files. |
| `get_file_outline` | Browse up to 30 headings in slide order, then continue at the indicated page. A short text excerpt stands in for a missing title. |
| `search_slides` | Try alternate terms against text and OCR anywhere in scope, including outside the initial 25. |
| `find_connections` | Search permitted pages for a path at one or two named endpoints. Results include page references, nearby text, landing locations and a continuation offset. An unnamed opposite endpoint is allowed. |
| `read_text_file` | Inspect up to five consecutive pages of extracted text. |
| `read_multiple_files` | Check two to five page references side by side. Both text tools return up to 1,200 characters per page and flag truncation. |
| `read_presentation_document` | Choose one known reference or a pair for the reader. |
| `render_slide_region` | Ask for source pixels at the resolution needed for the current question during text-first reading. |
| `inspect_region` | Zoom into one or two rectangles on this page, keeping the overview. High uses whole-slide percentages from the top left. |
| `read_page_text` | Check text or OCR in excerpts of up to 3,200 characters, with a continuation offset. Check layout and units against the page. |
| `inspect_endpoints` | See up to nine subjects with nearby labels. No measured line or readable OCR is required. |
| `trace_connections` | See up to six route rows with unmarked endpoint crops and a highlighted path. Focus by label or location for up to two rows. |
| `inspect_label` | Locate one or two literal labels and zoom into their surroundings. |
| `inspect_connection_detail` | Inspect endpoint crops, possible alternative captions and proposed continuations when available. Proposals are unverified. |
| `inspect_attachments` | Check the original PowerPoint object evidence for a selected connection when available. |
| `inspect_strokes` | Compare a page or region with local contrast at the same scale. A region also includes the full overview. |

In **Admin Panel → Functions → Slide Pilot → Valves**, `DOCUMENT_TOOLS` defaults to **Auto**. It starts tool selection for two named files, recognizable comparison or document questions, and empty searches. High also offers planning for a connection question with multiple candidates and indexed paths in scope. A graph on an unrelated page alone does not trigger planning. An ordinary lookup can go straight to the reader. If the first High read signals missing or partial evidence and there are alternatives to search, the model can look again, excluding that page. When there is only one ranked alternative left in the entire scope, High can read it directly. Choose **Always** to offer tools before every unpinned question, or **Off** for ranked reading alone. Pins, inventory and the `Search:` and `Keywords:` diagnostics bypass planning.

The configured vision model chooses document retrieval tools in a separate text-only conversation at the selected effort. Planning allows up to six tool calls. Planning, recovery and visual reads share the reading deadline. If the first native tool request is rejected or returns no calls, the Pipe can request JSON actions with the same validation. Failed planning keeps the ranked results. The timer shows progress and the expanded effort summary records tool names. The model decides which tools it needs.

The **page tools** run during single-page High reading, including on pins and with document planning turned off. Each action shares `HIGH_DETAIL_RETRIES` with ordinary detail crops and automatic checks. The default allows two additional reads per page. Zero disables these tools and detail review. The reader can answer immediately. A tool result can lead to a different tool, with at most 24 prior path records and 24 subject locations retained on that page. If the provider explicitly rejects native tools, the same schemas are available through validated JSON. Invalid and duplicate requests consume a pass without running the tool. A rejected sheet can be resized once. All reads share the High deadline.

Tools can read only visible slides in the package, restricted to exact filenames when supplied. They cannot open local paths or download files. A visual read gets the question and complete images with source labels for comparisons. Document planning transcripts and earlier answer guesses stay out of the visual request. A visual comparison sends one full image per selected page. The separate High detail pass applies to single-slide reads.

## Optional Nemotron 3.5 reranking

1. Register the reranker on the existing server-managed Open WebUI connection and grant the intended users access. Set the Function's `RERANK_MODEL` to its exact registered ID, including any WebUI prefix. An example served ID is `nvidia/Nemotron-3.5-Rerank-1B-BF16`. A blank value disables reranking. No packaging change, extra URL or API key is needed.
2. Source libraries always rerank extracted text so scoring 25 candidates requires no page rendering. The Pipe derives `/team/classify` from a base ending in `/team/v1` and reuses the connection's authentication. It follows [NVIDIA’s Nemotron 3.5 Rerank 1B serving guide](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16) and expects one raw score per query and document pair.
3. Test with `Search: Tell me about "Your exact slide title"`. Look for the number reranked, elapsed time, the top five and each candidate's initial and reranker positions. Exact PowerPoint titles take priority, followed by exact opening phrases and contiguous phrase matches. Next come explicitly requested connections, co-occurring label pairs and identifier matches. A two-file comparison also preserves a place for each file. Duplicate titles can still be ambiguous.

The Pipe scores up to 25 candidates with up to four requests in flight per question. It keeps five and skips scoring when there is only one match. The default `RERANK_TIMEOUT_SECONDS` is 60 for the entire batch, in addition to the reading budget. On error or timeout it discards partial scores, reports the fallback and uses the previous order. The `RERANK_IMAGES` setting applies only to legacy packages.

## Questions to try

| Message | What it checks |
|---|---|
| `Check library` | Approved administrators can check index coverage, including incomplete pages. Folder mode also verifies source PDFs and tests local rendering. |
| `List decks` | Shows the available decks and whether hybrid search includes slide image vectors. Calls neither model. |
| `Trace: routing.pptx slide 2` | Checks the measured geometry and landing labels on a single page without a model call. |
| `Search: Where does Saffron route a label mismatch at Canyon depot?` | Shows up to five candidates and their keyword, identifier, text and image ranks where available. Uses at most one query embedding and optional reranking. Skips Inkling. |
| `Where does Saffron route a label mismatch at Canyon depot?` | Reads slides independently and requests visual evidence as needed. |
| `Low: In routing.pptx slide 2, what is the title?` | Reads the specified slide directly. |
| `Compare the arrows on slides 2 and 3 in flows.pptx` | Sends two full slides together. The provider must accept two images. |
| `Keywords: Where is Juniper?` | Skips query embedding, reranking and document tools for this turn. |

## Try it with seven sample slides

1. Download [the demo data](dist/slide_pilot_demo_data.json) and [the demo Pipe](dist/slide_pilot_demo.json) using **Download raw file** and transfer it to the computer with an admin browser session. Only the two synthetic decks are included. The demo needs no Docker build or embedding endpoint.
2. Check that **Admin Panel → Functions** is available. Open the menu beside **Create**, choose **Import JSON** and import the data JSON first. Leave the data Filter disabled and non-global. Import the chat Pipe JSON second. Functions run Python on the server. Review the source before accepting the warning. This package starts disabled. If the UI reports success but does not update, reload Functions and look for **Slide Pilot Demo** before retrying.
3. Open the chat Pipe’s **Valves** gear. Set `VISION_MODEL` to the exact ID of the server's approved vision model. Leave `EMBED_MODEL` and `ALLOWED_USERS` empty for now. Configure the separate renderer for the demo ID `slide_pilot_demo` if needed. Save and enable the chat Pipe. Refresh the model list.
4. Open **Admin Panel → Settings → Models → Slide Pilot Demo → Edit → Access**. Choose **Private**. Remove any broad grants, then select **Add Access** and grant **Read** to specific users or a group. Save with **Save & Update**. After adding grants the list may show **Shared**. Check [per-model access settings](https://docs.openwebui.com/features/models/model-settings/) instead of relying on hiding a model.
5. Return to **Functions → Slide Pilot Demo → Valves**. Set `ALLOWED_USERS` to comma-separated Open WebUI account IDs, including your own. Trusted, verified account email addresses also work, for example `alice@example.org,bob@example.org`. Save. Use stable IDs if email addresses can change or registration is open. Users need access to the underlying vision model too.
6. Start a new chat, pick **Slide Pilot Demo** and send `List decks`. Expect seven slides across `flows.pptx` and `routing.pptx`. This checks access and the package without calling either model. Then try `In routing.pptx slide 2, where does Saffron route a label mismatch?` Look for **Juniper (S-233)** and a citation to slide 2. Repeat without the filename and slide number to test retrieval. See [more evaluation cases](EVALUATION.md).

Tested on Open WebUI v0.13.4-slim using simulated upstream model responses. Other releases may change the UI or internal Python APIs. In that version the browser console sometimes reported `f.set is not a function` after a successful import. Reloading showed the saved Function.

## Vision settings and troubleshooting

- `VISION_MODEL` selects the default deployment. Low and Medium request `reasoning_effort=low` and `medium`. High uses `HIGH_REASONING_EFFORT` and can use a separate `HIGH_VISION_MODEL`. Select an effort the provider supports or choose `Open WebUI` to leave it unset.
- `HIGH_MAX_SLIDES` accepts 1 through 5 and defaults to 3. `HIGH_TIMEOUT_SECONDS` defaults to 900, shared across candidates. An intervening proxy or the provider can end the request sooner.
- Open WebUI may retain older saved values. `Check vision settings` reports ordinary and diagram limits and conflicting model settings to approved administrators without printing prompts or credentials. A response with `finish_reason=length` indicates truncation. A response with `finish_reason=stop` and no final answer can also indicate a chat template or reasoning parser issue.
- If search succeeds but the diagram remains unclear, try the same question on a pinned slide. To check a 2,400-pixel view of the source, use the packaging image to render a PNG beside the data package. Inspect it locally or in another approved vision chat.

```sh
sh package.sh --extract data/packages/slide_pilot_vision_data.py --deck "YourDeck.pptx" --slide 2
```

## Keep the slides private

- **Both controls matter.** Open WebUI manages visibility and access to the model. The Pipe checks the signed-in account supplied by Open WebUI on every call, including `List decks`. An empty allowlist denies everyone, including admins using chat. No wildcard, group name or display name is accepted by the Pipe. If sharing with a group, list each approved member in the Valve too. Update both controls when membership changes.
- Verify with a regular approved account and a separate unapproved account. The latter should have no access to the model. If accidentally granted model access, it should still receive **Access denied** from the Pipe. To suspend all Pipe responses, clear `ALLOWED_USERS` and save.
- **Trust the server administrators.** Anyone who can read the library folder, Data Function, previous data exports or server backups can recover slide contents. Compression provides no encryption. Open WebUI can expose Function names and descriptions to other signed-in users, so avoid sensitive identifiers in those fields. Protect the JSON, generated Python, local cache and chat history as carefully as the original decks. Revocation cannot recall copied answers. Avoid sharing chats outside the audience.
- Every approved user can query **every slide in the package**. The library folder or Data Function contains complete PDF files, which can include metadata and attachments. Use approved, sanitized sources. For another audience, put only their approved decks in `decks/`, choose a separate ID and display name, and repeat the access setup. A different ID alone does not filter the files.
- The Pipe has no direct telemetry client. The reader receives the question, selected filenames, titles, text and OCR excerpts and any requested images. Hybrid search sends the search question to the embedding provider. Optional reranking sends the question and up to 8,000 characters of title and extracted text per candidate, including OCR. Verify that these providers, server logging, plugins, chat sharing, telemetry settings and outbound network controls meet your site's requirements. Importing the Function does not change server-wide settings.

## Package your own PowerPoints and PDFs

The commands below create two Functions. For a large collection on the WebUI host, follow [folder mode](#large-libraries-on-the-webui-host) instead.

On the preparation machine, use the updated source and [build the image](BUILD.md) once. The default tag is `localhost/slide-pilot:visual-v1`. The packager mounts current Python files. Set `SLIDE_PILOT_IMAGE` only to choose a different compatible image. Set `ENGINE=podman` when needed. A legacy image can still run basic extraction with a warning when enhanced OCR is unavailable.

1. Place only the intended, trusted `.pptx` and `.pdf` files directly in `decks/`. Wait for transfers to finish. The folder is scanned without subdirectories. Hidden PowerPoint slides are skipped.
2. Run the following in the project directory, one build at a time per ID.

```sh
sh package.sh
```

3. Transfer **`data/packages/slide_pilot_data.json`** and **`data/packages/slide_pilot.json`** and follow the same import and access steps for **Slide Pilot**. The adjacent `.py` file contains the exact Function source for review. Keep private builds under `data/`, outside version control.
4. For data updates, rerun the command and update only the disabled Data Function from the new `_data.py`. Restart the separate renderer if used. Changes to `decks/` do not reach Open WebUI until the updated package is installed.

Other packaging options include the following.

```sh
# Recreate the synthetic demo in data/packages/
sh package.sh --sample
# Use a distinct ID and picker name for another set of approved decks
sh package.sh --id slide_pilot_ops --name "Slide Pilot Operations"
```

The default job has networking disabled. It does not need `.env` or Nemotron. If using Compose, `docker compose run --rm pilot` with the local image is also a one-time offline packaging job. There is no new web address to open. Previously launched UI and API containers are independent of this package.

## Optional Nemotron hybrid search

### Test Nemotron 3.5 Embed 8B on vLLM

Start on the packaging machine. Keep your credentials and CA private. Update the packager source and [build the image](BUILD.md) before preparing your hybrid library.

```ini
EMBED_BASE=https://gateway.example.org/team/v1
EMBED_MODEL=nvidia/Nemotron-3.5-Embed-8B-BF16
EMBED_STYLE=vllm
IMAGE_EMBED=1
```

Substitute your actual base URL and the exact ID served by vLLM or its gateway. Set `EMBED_KEY` to the raw bearer token locally. `EMBED_USE_CHAT_KEY=1` selects `CHAT_KEY` instead, only on the same origin. For internal HTTPS place the model gateway CA in `certs/model-ca.pem`. Your pip CA remains separate.

```sh
sh package.sh --check-embed
```

This diagnostic never mounts your decks or writes an index. For an API base ending in `/v1`, the check compares your model ID with the provider's model list, then tests embeddings even if listing is unavailable. It sends synthetic text and, when `IMAGE_EMBED=1`, two generated PNGs. Look for **TEXT OK**, **QUERY OK**, **IMAGE OK** and **VISUAL MATCH OK**. The last check asks whether a text query for a red circle ranks its image ahead of a blue square. It is a basic retrieval check. Validate difficult diagrams separately.

| Result | What to check |
|---|---|
| Model ID missing or unknown | Use the exact served alias, including case. A model name from another deployment might differ. A missing listing is inconclusive if the POST succeeds. |
| POST returns HTTP 404 | Confirm the gateway prefix and the embedding route forwarded to the pooling server. The chat service can be reachable independently. A GET-only error from `/v1/models` does not block the check. |
| Text succeeds, image fails | Verify that the deployment accepts image content and uses the Nemotron retrieval template. NVIDIA's vLLM example includes `--chat-template-content-format openai`. Check gateway request size limits too. |
| Identical image vectors or VISUAL MATCH REVIEW | Verify the server passes image content to the model. Inspect the template and evaluate a known diagram before relying on visual retrieval. |

The example uses [NVIDIA's vLLM format for Nemotron 3.5 Embed 8B](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16#online-serving). Choose the style your deployment exposes and rerun the check after changing it. There is no automatic retry against another route.

| `EMBED_STYLE` | POST route for a base ending in `/team/v1` | Payload |
|---|---|---|
| `vllm` | `/team/v2/embed` | [vLLM Embed v2](https://docs.vllm.ai/en/stable/models/pooling_models/embed/) with query or document inputs |
| `vllm-v1` | `/team/v1/embeddings` | vLLM messages using the Nemotron 3.5 template, including image URL blocks. Requires a gateway that passes messages through. |
| `nim` | `/team/v1/embeddings` | NVIDIA NIM input type and modality |
| `prefix` or `server` | `/team/v1/embeddings` | Text with local prefixes or raw text. Use `IMAGE_EMBED=0`. |

### Build and verify a private test model

With image embeddings enabled, hybrid packaging sends both extracted text and rendered slides to your configured provider. Try the synthetic slides first by adding `--sample` below. Use only approved decks and providers for real data.

```sh
sh package.sh --hybrid --id slide_pilot_vision --name "Slide Pilot Vision"
```

1. Import the disabled `slide_pilot_vision_data.json` Filter first, then `slide_pilot_vision.json` using the access steps above. Your existing keyword model stays in place.
2. Register the same embedding model in a server-managed [OpenAI-compatible connection](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible/) in Open WebUI. Use the provider base ending in `/v1`. For vLLM v2 the Pipe derives the sibling `/v2/embed` URL on that connection and uses its credentials. A custom packaging `EMBED_URL` stays local and cannot reroute queries on the WebUI server. Verify that the WebUI server trusts the provider's CA.
3. Set the Function's `EMBED_MODEL` to the registered model ID, including a WebUI connection prefix if applicable. Keep the vision model and allowlist configured. Grant approved users access to both models. No change to global Documents settings is needed.
4. `List decks` confirms the package contains image vectors when hybrid search is enabled. It makes no embedding call. Ask an ordinary question **without a slide number**. Expand the effort summary below the answer and look for **Hybrid search used text and slide image vectors.** If the query call fails, the Pipe reports the fallback and uses keywords. A blank `EMBED_MODEL` always uses keywords.

## Deployment limits

The Pipe uses the last user message. Ranking combines phrase and title matches, measured paths, requested label pairs, BM25, identifiers and optional vector channels. The small chat Function includes [pipe.py](pipe.py), [slide_core.py](slide_core.py), [connector_evidence.py](connector_evidence.py) [raster_trace.py](raster_trace.py) and [page_evidence.py](page_evidence.py). In two-Function mode the Data Function holds a compressed library, which is decoded in server memory. Large uploads may hit browser, proxy, database or memory limits. Folder mode keeps source PDFs on disk. A citation identifies a source selected for the request. Verify consequential answers against the original presentation.
