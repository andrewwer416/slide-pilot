# Slide Pilot 3.5.1 for Open WebUI

Slide Pilot exposes one chat model. Inkling reads the selected text first and calls `render_slide_region` when it needs visual evidence. An ordinary title lookup can finish without rendering a single image. Search still uses Nemotron text and image embeddings when enabled.

Choose **[folder mode](#large-libraries-on-the-webui-host)** when WebUI can read a private folder and has local PDFium. Only the small chat Pipe goes through the browser. For smaller libraries, the [two-Function workflow](#two-function-installation) keeps the library in a disabled Data Function.

Both modes export PowerPoints to PDF during packaging and retain input PDFs as provided. Each visible slide maps to its original slide number and a PDF page. The PDF preserves the drawing used to generate new pixels. Embeddings alone cannot reconstruct a slide. OCR and image embeddings use temporary pixels. No per-slide rasters are retained in new packages.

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

Keep your working Dockerfile, packaging image, scripts, certificates and embedding settings. Put approved decks in `decks/` and wait for copies to finish. Keep the same ID to reuse compatible cached OCR and embeddings. For a first test without any provider calls, substitute `--sample --folder --id slide_pilot_demo` and use the demo ID in every command.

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

1. In **Admin Panel → Functions**, back up your existing Pipe privately and replace its code with `data/packages/slide_pilot_vision.py`. For a fresh installation import only `data/packages/slide_pilot_vision.json`. Keep the old Data Function disabled if present.
2. In the Pipe's administrator **Valves**, set `LIBRARY_DIR` to the printed container path and leave `RENDER_URL` blank. Retain your `VISION_MODEL`, `EMBED_MODEL`, optional `RERANK_MODEL` and `ALLOWED_USERS`. Confirm [private model access](#keep-the-slides-private) before enabling chat.
3. As an approved administrator, send `Check library`. It opens every referenced PDF and renders one small page locally without calling a model. Then try `List decks`, `Search: <slide title>` and a pinned diagram question. Search uses the cached text and vector index. Only visual reads open the selected PDF during ordinary chat.

### Updates and large-file limits

- **Changed decks**. Run the same `--folder` command again. Repeat `--copy-to` only if using a volume copy. The next chat loads the new index. No Function edit or restart is needed. Stop after a failed build and resolve the error before copying.
- **Code changes only**. Run `sh package.sh --code-only --folder --id slide_pilot_vision --name "Slide Pilot Vision"` and replace the Pipe's Python. Always include `--folder` for this mode.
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

Keep your working Dockerfile, image, `pilot.sh`, local configuration and certificates. Back up the current Function privately. Copy the updated project files into your project, keep the original approved presentations in `decks/` and run the original packaging command with the same ID.

```sh
sh package.sh --hybrid --id slide_pilot_vision --name "Slide Pilot Vision"
```

A one-time source rebuild is necessary. Existing 2.x packages do not contain the PDF sources. The packaging job reuses matching cached embeddings. It may call the embedding provider for missing or changed inputs. The legacy `--refresh` command only preserves an older image-based package.

1. Import `data/packages/slide_pilot_vision_data.json` in **Admin Panel → Functions**. Keep it disabled and non-global. Preserve the generated ID. The Pipe looks up this exact data Function after checking the signed-in account.
2. Disable the existing chat Pipe, replace its code with `data/packages/slide_pilot_vision.py` and save. For a fresh installation, import `slide_pilot_vision.json` instead. Keep the Pipe private and confirm `ALLOWED_USERS`, `VISION_MODEL`, `EMBED_MODEL` and any `RERANK_MODEL`.
3. Configure the separate renderer if required. Enable the chat Pipe. As an approved administrator, run `Check renderer` in **Slide Pilot Vision**, then `List decks`. Ask a title question and a diagram question. Expand the effort summary to see **extracted text only** or **render_slide_region**.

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
| High (default) | Dense diagrams or an uncertain match | 15 minutes total | Up to three results, one at a time |

High can recheck fine detail on the same slide and try another candidate when the reader reports missing or partial evidence. It keeps an answer with an unrelated caveat. If a later slide fails or times out, it preserves earlier partial findings with their sources. A confident mistake can still end the search early. Pinning one or two slides skips retrieval and keeps the model on those slides at every effort level.

One line shows the current step and total elapsed minutes and seconds. It updates each second, keeps counting across candidates and disappears when the answer arrives. Expand the effort and duration below the answer for retrieval details. Live updates require an Open WebUI event connection.

![Timer during the second candidate in a simulated Open WebUI chat](docs/timer.png)

### Live partial answers

In High, the same chat message shows the latest partial answer while the next detail view is being checked. It updates when a read finishes. The clock still ticks every second. The preview uses completed answer text, excludes the provider's private reasoning field and requires no extra model calls.

![Open WebUI 0.13.4 showing live progress for a simulated five-item question](docs/live-review.png)

- **Checking now** identifies the current item when the reader has supplied a location or there is only one item left. The preview counts matches and items with **No connection** separately. Disputed readings stay open for a fresh look while time and passes remain.
- The live table shows up to 24 rows with open items first. Other partial answers can appear as a short text excerpt. If the reader has no findings yet, only the activity and timer appear.
- Treat intermediate matches as provisional. The next read may contradict them. Changing slides clears the current preview, and the final answer replaces it when the review ends. Stopping the response clears the preview. Clients without an event connection still receive the final answer.

If the Valves button is missing, check [Allow Chat Controls and Allow Chat Valves](https://docs.openwebui.com/features/authentication-access/rbac/permissions/) with the administrator. The [custom model controls menu and slider](https://docs.openwebui.com/features/models/) require a server-managed provider model. Slide Pilot uses [UserValves](https://docs.openwebui.com/reference/plugins/arguments-and-valves/) so users can share one Pipe and one copy of the slides.

## When the model needs pixels

The reader receives up to 8,000 characters of text and OCR per selected page. It can answer from that text. For visual questions it can request a whole page or choose a region with normalized coordinates and a long edge of 1,024 to 4,800 pixels. The tool binds the source to the already selected pages. A region request also includes a full overview. For a comparison the reader can request both full pages.

PDFium draws the region directly from the page, preserving vector detail and avoiding a full high-resolution page allocation for a small selection. Each image is limited to approximately 16 megapixels. A low-resolution embedded screenshot and provider-side image scaling can still limit accuracy. Gateways that reject native tool fields can use the validated JSON request fallback. Vision calls receive the question and images separately from the tool conversation.

### How High decides whether to zoom

For an automatically selected PDF-backed slide, High starts with extracted text. If the reader requests pixels and detail review is enabled, its first visual call gets a whole-page overview at up to 2,400 pixels. The relevance check shares this call. It adds no separate model request.

- **Skipped details** means the reader declined the candidate, had no useful answer or gave no concrete basis for zooming. A clearly unrelated text record can be skipped before rendering. High continues to the next candidate if one is available.
- **Relevant evidence identified** means the reader described a specific visible clue in a short internal summary or supplied at least one definite item finding. The summary stays out of later prompts. The reader can still misjudge relevance or omit the requested summary.
- **Checking partial findings** means Inkling gave a partial answer without the expected visual evidence line. High can still honor its request for a closer view.
- **Checking tool selection and requested view** means the document tools selected this page and the reader explicitly requested another view. In the absence of a visual evidence line, the selected page can get one closer look to establish support. A reader that explicitly reports an unrelated page is still skipped.
- **Stopped details** means neither the overview nor the first closer read produced a supported finding. High moves on instead of spending the remaining passes searching that slide.

An explicit slide number bypasses this relevance check. Use a pinned High question to investigate a slide that the automatic search passed over. Low, Medium and two-slide comparisons keep their existing behavior.

### How a partial answer guides the next view

For matching tasks, High asks Inkling to inventory the requested items before checking relationships. An item can have zero, one or several connections. The reader returns an **Item** and **Finding** table.

| Finding | What it means |
|---|---|
| A label | The reader reports a visible match. High asks for direct evidence and rejects common expressions of inference, proximity and guessing. |
| **No connection** | The reader reports that the item is visible and has no link to the requested destinations after checking the surrounding area on the full page. This is a completed finding. |
| **Unresolved** | The reader needs more evidence or two reads disagree. A faint line or a cropped endpoint belongs here. |
| **Not shown** | The requested item itself is absent from this slide. |

Each unresolved item can have its own source coordinates. High prioritizes the least inspected areas and can fit nearby open items into one view. Each slide has its own table. The reader gets the question and remaining labels, with earlier assignments and private reasoning excluded. A fresh read can settle a disagreement by independently repeating one of the earlier findings. If the reads still disagree or the budget runs out, the row stays unresolved.

The effort summary reports supported findings out of the items identified, including verified absences of a connection. It cannot count items the reader missed entirely or detect a confidently misread line. The Pipe merges well-formed two-column tables by unique item name and accepts short labels from readers that omit the requested direct-match prefix. Prose cannot reliably update individual rows. High keeps the last table and can continue to outstanding locations within the existing budget.

A question about one part of a slide can use all its passes there. When a slide-wide question has missing items of unknown location, the reader can request `DETAIL SCAN`. For broad questions, High also checks whether two close-ups and the next proposed crop all miss the same outer 40% of the page. In that case it can inspect that area with the overview in one request. This fallback uses the question wording and the actual positions of earlier close-ups. It does not require a fixed tour of the slide.

### When a larger whole page is rejected

Keep `VISION_MAX_IMAGE_EDGE=4800` for the full resolution range. This shared Valve applies to every PDF render, including the first read, overviews, close-ups and High retries. It controls the maximum long edge of each individual image. Reduce it only for a known provider limit. `VISION_MAX_TOKENS` controls output tokens separately. A value of `0` omits that parameter from the Pipe's request.

The Pipe measures the combined base64 image data before each High PDF detail pass, including its fallback. The new `HIGH_DETAIL_IMAGE_MIB` Valve defaults to 4 MiB. This is a local starting point for gateways that reject large requests. Text, JSON, the initial read, comparisons and Low or Medium calls are outside this budget. The provider can also enforce other limits. Set the Valve to 0 to disable local byte sizing or raise it after testing a larger allowance.

When a request exceeds the budget, Slide Pilot first tries to make room for close-ups by shrinking the overview. It scales other images as needed and measures the encoded PNGs again. The summary reports the dimensions sent to WebUI, the combined size and **fitted from** when the original images were larger. Resizing can reduce fine detail. Check the model's answer against the source.

For example, High may read a 2,400-pixel page, get a partial answer and request a 4,800-pixel whole page. If the provider rejects that larger input, Slide Pilot can try the same page at 3,200 pixels during the same detail pass. A partial answer citing low contrast can then trigger another review with overlapping views. A matching question asks the reader to verify the assignments in both directions. The next slide or question can use the full resolution again.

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
| **Whole source page** | One uninterrupted view when the reader asks for `DETAIL PAGE` or a path leaves a crop in an unknown direction. If the page has already been inspected at the maximum setting, High can try overlapping sections. |
| **Full coverage** | The overview and two overlapping sections spanning the long axis of the page. The central 20% appears in both. The model can ask for these with `DETAIL OVERLAP`. |

A partial answer that identifies unresolved matches can trigger another inspection within the configured time and pass limits. If the path continues outside the actual PDF page, Slide Pilot cannot recover the missing portion.

If a provider rejects several images with a generic HTTP 400 or 422 or reports an input limit, High can retry with one PNG. **Overview + close-up** keeps the complete page and the requested close-ups separated by gray gaps. For overlapping sections, the fallback may use the specifically clipped side together with the overview, or one complete page when the location is unclear. High avoids repeating the rejected image count or a larger count for that slide during that review. Authentication, authorization, rate limits and explicit content filtering do not trigger this fallback.

To update a 3.x folder installation, run `sh package.sh --code-only --folder --id slide_pilot_vision --name "Slide Pilot Vision"` using the existing ID. Replace only the chat Pipe code and keep your current Valves. The existing library, mounted files and embeddings stay in place.


## Automatic document tools

Ask a normal question such as “How does the handoff change between Design.pptx and Operations.pdf?” Naming two files reserves candidates for each. The model can inspect either file, then hand the reader one page from each for a comparison. A supported comparison must cite both. You can also pin a pair directly with “Compare Design.pptx slide 4 with Operations.pdf page 7.”

The Function packages seven read-only tools, their argument schemas and the [instructions sent to the model](pipe.py). Open WebUI needs no separate tool installation or MCP server. These tools are private to this Pipe. Users do not type tool names or enable them in chat.

| Model tool | What Inkling can do |
|---|---|
| `find_files` | Locate files by name or topic. An empty query lists up to 25 files. |
| `get_file_outline` | Browse up to 30 headings in slide order, then continue at the indicated page. A short text excerpt stands in for a missing title. |
| `search_slides` | Try alternate terms against text and OCR anywhere in scope, including outside the initial 25. |
| `read_text_file` | Inspect up to five consecutive pages of extracted text. |
| `read_multiple_files` | Check two to five page references side by side. Both text tools return up to 1,200 characters per page and flag truncation. |
| `read_presentation_document` | Choose one known reference or a pair for the reader. |
| `render_slide_region` | Ask for source pixels at the resolution needed for the current question. |

In **Admin Panel → Functions → Slide Pilot → Valves**, `DOCUMENT_TOOLS` defaults to **Auto**. It starts tool selection for two named files, recognizable comparison or document questions, and empty searches. An ordinary lookup can go straight to the reader. If the first High read signals missing or partial evidence and there are alternatives to search, the model can look again, excluding that page. When there is only one ranked alternative left in the entire scope, High can read it directly. Choose **Always** to offer tools before every unpinned question, or **Off** for ranked reading alone. Pins, inventory and the `Search:` and `Keywords:` diagnostics bypass planning.

The configured vision model chooses the tools in a separate low-effort, text-only conversation. Each question allows one planning session of up to six tool calls in 30 seconds. Initial planning adds time before vision. Recovery shares the remaining High budget. If the first native tool request is rejected or returns no calls, the Pipe can request JSON actions with the same validation. Failed planning keeps the ranked results. The timer shows progress and the expanded effort summary records tool names. The model decides which tools it needs.

Tools can read only visible slides in the package, restricted to exact filenames when supplied. They cannot open local paths or download files. A visual read gets the question and complete images with source labels for comparisons. Tool transcripts and earlier guesses stay out of the visual request. A visual comparison sends one full image per selected page. The separate High detail pass applies to single-slide reads.

## Optional Nemotron 3.5 reranking

1. Register the reranker on the existing server-managed Open WebUI connection and grant the intended users access. Set the Function's `RERANK_MODEL` to its exact registered ID, including any WebUI prefix. An example served ID is `nvidia/Nemotron-3.5-Rerank-1B-BF16`. A blank value disables reranking. No packaging change, extra URL or API key is needed.
2. Source libraries always rerank extracted text so scoring 25 candidates requires no page rendering. The Pipe derives `/team/classify` from a base ending in `/team/v1` and reuses the connection's authentication. It follows [NVIDIA’s Nemotron 3.5 Rerank 1B serving guide](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16) and expects one raw score per query and document pair.
3. Test with `Search: Tell me about "Your exact slide title"`. Look for the number reranked, elapsed time, the top five and each candidate's initial and reranker positions. Exact PowerPoint titles take priority, followed by exact opening phrases and contiguous phrase matches. A two-file comparison also preserves a place for each file. Duplicate titles can still be ambiguous.

The Pipe scores up to 25 candidates with up to four requests in flight per question. It keeps five and skips scoring when there is only one match. The default `RERANK_TIMEOUT_SECONDS` is 60 for the entire batch, in addition to the reading budget. On error or timeout it discards partial scores, reports the fallback and uses the previous order. The `RERANK_IMAGES` setting applies only to legacy packages.

## Questions to try

| Message | What it checks |
|---|---|
| `List decks` | Shows the available decks and whether hybrid search includes slide image vectors. Calls neither model. |
| `Search: Where does Saffron route a label mismatch at Canyon depot?` | Shows up to five candidates and their keyword, identifier, text and image ranks where available. Uses at most one query embedding and optional reranking. Skips Inkling. |
| `High: Where does Saffron route a label mismatch at Canyon depot?` | Reads slides independently and requests visual evidence as needed. |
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

- `VISION_MODEL` selects the default deployment. Low and Medium request `reasoning_effort=low` and `medium`. High requests `xhigh` by default and can use a separate `HIGH_VISION_MODEL`. If your provider only accepts `high`, set `HIGH_REASONING_EFFORT` to `high`.
- `HIGH_MAX_SLIDES` accepts 1 through 5 and defaults to 3. `HIGH_TIMEOUT_SECONDS` defaults to 900, shared across candidates. An intervening proxy or the provider can end the request sooner.
- `VISION_MAX_TOKENS=0` leaves the token budget to the provider. Open WebUI may retain older saved values. `Check vision settings` reports limits and conflicting model settings to approved administrators without printing prompts or credentials. A response with `finish_reason=length` indicates truncation. A response with `finish_reason=stop` and no final answer can also indicate a chat template or reasoning parser issue.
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

On the preparation machine, keep your working Dockerfile, `pilot.sh` and local image. The `package.sh` script mounts the current Python files into the existing image. Set `SLIDE_PILOT_IMAGE` in your shell if its tag differs from `localhost/slide-pilot:latest`. Set `ENGINE=podman` if needed. See [build instructions](BUILD.md) for a fresh image, RHEL 9, a private redhat.repo and pip certificates.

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

Start on the packaging machine. Keep your existing image, Dockerfile, `pilot.sh`, API key and CA. Update the packager scripts in the project. If creating a new `.env`, use `.env.example` as a starting point. Check these entries in your local `.env` and remove any old `EMBED_URL` override unless you have an explicit route from your gateway administrator.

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

The Pipe uses the last user message. Ranking combines phrase and title matches, BM25, identifiers and optional vector channels. The small chat Function includes [pipe.py](pipe.py) and [slide_core.py](slide_core.py). In two-Function mode the Data Function holds a compressed library, which is decoded in server memory. Large uploads may hit browser, proxy, database or memory limits. Folder mode keeps source PDFs on disk. A citation identifies a source selected for the request. Verify consequential answers against the original presentation.
