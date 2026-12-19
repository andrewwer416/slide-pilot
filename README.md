# Slide Pilot 3.0 for Open WebUI

Slide Pilot exposes one chat model. Inkling reads the selected text first and calls `render_slide_region` when it needs visual evidence. An ordinary title lookup can finish without rendering a single image. Search still uses Nemotron text and image embeddings when enabled.

Two Open WebUI Functions separate updates to the model from updates to your library.

| Function | Contents | What to do |
|---|---|---|
| Slide Pilot Vision | Chat Pipe, retrieval logic and private model tools | Enable only for approved users. Replace this small Function for code updates. |
| Slide Pilot Vision Data | Visible page map, titles, text, OCR, optional embeddings and one PDF per distinct source | Import as a Filter. **Leave it disabled and non-global.** Replace it when the data or indexing settings change. |

A PowerPoint is exported to PDF during packaging. An input PDF is retained as provided. The PDF preserves the page drawing used to generate new pixels. Embeddings alone cannot reconstruct a slide. New packages contain no saved per-slide thumbnails or full-page rasters. OCR uses temporary files and image embeddings use temporary pixels. Old caches from previous versions remain on the packaging machine.

## Check the actual WebUI server first

1. Download [Slide Pilot Renderer Check](dist/slide_pilot_renderer_check.json). In **Admin Panel → Functions**, use **Import JSON**. Review [the source](renderer_check.py), enable the check temporarily and refresh the model picker.
2. As an administrator, start a chat with **Slide Pilot Renderer Check** and send `Check renderer`. It renders a blank PDF page locally. It needs no slides, model connection or Internet access. Disable the check afterward.
3. **Local PDF renderer OK** means the Pipe can use the built-in environment. Leave `RENDER_URL` blank. If unavailable, use the [separate renderer](#separate-renderer) on the packaging machine. No WebUI container change is needed for either path.

The local test passed on the full Open WebUI image available during development and reported unavailable on v0.13.4-slim. Whether PDFium is installed depends on your server image.

## Upgrade from 2.x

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

This optional service uses the existing Slide Pilot image on the preparation machine. It loads one trusted `_data.py` file by parsing its data literal. It receives only a source fingerprint, page number, resolution and optional rectangle. The Pipe sends no query, filename, model key or PDF to the renderer. It checks TLS and refuses redirects.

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

If the Valves button is missing, check [Allow Chat Controls and Allow Chat Valves](https://docs.openwebui.com/features/authentication-access/rbac/permissions/) with the administrator. The [custom model controls menu and slider](https://docs.openwebui.com/features/models/) require a server-managed provider model. Slide Pilot uses [UserValves](https://docs.openwebui.com/reference/plugins/arguments-and-valves/) so users can share one Pipe and one copy of the slides.

## When the model needs pixels

The reader receives up to 8,000 characters of text and OCR per selected page. It can answer from that text. For visual questions it can request a whole page or choose a region with normalized coordinates and a long edge of 1,024 to 4,800 pixels. The tool binds the source to the already selected pages. A region request also includes a full overview. For a comparison the reader can request both full pages.

PDFium draws the region directly from the page, preserving vector detail and avoiding a full high-resolution page allocation for a small selection. Each image is limited to approximately 16 megapixels. A low-resolution embedded screenshot and provider-side image scaling can still limit accuracy. Gateways that reject native tool fields can use the validated JSON request fallback. Vision calls receive the question and images separately from the tool conversation.

High can request up to `HIGH_DETAIL_RETRIES` additional visual reads per single slide (default 2) within the existing shared deadline. It stops on a supported answer, an error, a repeated view or a limit. A failed closer read preserves partial findings. Image-dependent questions can require an extra model turn. The renderer is an internal tool of the Pipe. No MCP client or user tool installation is required.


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

- `VISION_MODEL` selects the registered deployment. Low and Medium request `reasoning_effort=low` and `medium`. High requests `xhigh` by default. If your provider only accepts `high`, set `HIGH_REASONING_EFFORT` to `high`. All three levels use the same model.
- `HIGH_MAX_SLIDES` accepts 1 through 5 and defaults to 3. `HIGH_TIMEOUT_SECONDS` defaults to 900, shared across candidates. An intervening proxy or the provider can end the request sooner.
- `VISION_MAX_TOKENS=0` leaves the token budget to the provider. Open WebUI may retain older saved values. `Check vision settings` reports limits and conflicting model settings to approved administrators without printing prompts or credentials. A response with `finish_reason=length` indicates truncation. A response with `finish_reason=stop` and no final answer can also indicate a chat template or reasoning parser issue.
- If search succeeds but the diagram remains unclear, try the same question on a pinned slide. To check a 2,400-pixel view of the source, use the packaging image to render a PNG beside the data package. Inspect it locally or in another approved vision chat.

```sh
sh package.sh --extract data/packages/slide_pilot_vision_data.py --deck "YourDeck.pptx" --slide 2
```

## Keep the slides private

- **Both controls matter.** Open WebUI manages visibility and access to the model. The Pipe checks the signed-in account supplied by Open WebUI on every call, including `List decks`. An empty allowlist denies everyone, including admins using chat. No wildcard, group name or display name is accepted by the Pipe. If sharing with a group, list each approved member in the Valve too. Update both controls when membership changes.
- Verify with a regular approved account and a separate unapproved account. The latter should have no access to the model. If accidentally granted model access, it should still receive **Access denied** from the Pipe. To suspend all Pipe responses, clear `ALLOWED_USERS` and save.
- **Trust the server administrators.** Anyone who can read Function code, history, exports or server backups can recover slide contents. Compression provides no encryption. Open WebUI can expose Function names and descriptions to other signed-in users, so avoid sensitive identifiers in those fields. Protect the JSON, generated Python, local cache and chat history as carefully as the original decks. Revocation cannot recall copied answers. Avoid sharing chats outside the audience.
- Every approved user can query **every slide in the package**. The Data Function contains complete PDF files, which can include metadata and attachments. Use approved, sanitized sources. For another audience, put only their approved decks in `decks/`, choose a separate ID and display name, and repeat the access setup. A different ID alone does not filter the files.
- The Pipe has no direct telemetry client. The reader receives the question, selected filenames, titles, text and OCR excerpts and any requested images. Hybrid search sends the search question to the embedding provider. Optional reranking sends the question and up to 8,000 characters of title and extracted text per candidate, including OCR. Verify that these providers, server logging, plugins, chat sharing, telemetry settings and outbound network controls meet your site's requirements. Importing the Function does not change server-wide settings.

## Package your own PowerPoints and PDFs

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

The Pipe uses the last user message. Ranking combines phrase and title matches, BM25, identifiers and optional vector channels. The small chat Function includes [pipe.py](pipe.py) and [slide_core.py](slide_core.py). The Data Function holds a compressed library, which is decoded in server memory. Large libraries may hit browser, proxy, database or memory limits. Start small. A citation identifies a source selected for the request. Verify consequential answers against the original presentation.
