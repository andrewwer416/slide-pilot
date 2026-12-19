# Slide Pilot for Open WebUI

Slide Pilot appears in your existing Open WebUI model picker as a [Pipe Function](https://docs.openwebui.com/reference/plugins/functions/). It uses a vision model already connected to that server, such as Inkling 2 Mini. One JSON file contains the Python Function and a snapshot of the slides. No separate Slide Pilot server, UI, port or model weights are needed.

## Choose how much reasoning to use

Select Slide Pilot alone in the chat. In [Open WebUI's chat Valves](https://docs.openwebui.com/features/extensibility/plugin/functions/pipe/), set **Effort**. The setting belongs to the current user. The server must allow chat Valves for the button to appear. Anyone with Slide Pilot access can also use a prefix for one message, even if the button is hidden.

| Setting | Try it once | Requested `reasoning_effort` | Vision time budget |
|---|---|---|---|
| Low | `Low: What is the title of slide 2 in routing.pptx?` | `low` | 30 seconds |
| Medium | `Medium: What is the receiving process at Canyon depot?` | `medium` | 3 minutes |
| High (default) | `High: Where does Saffron route a label mismatch at Canyon depot?` | `xhigh` | 15 minutes shared across candidates |

All three send the complete stored render with no zoom instructions or tool schema. The request uses the same registered **VISION_MODEL**. The effort field cannot change a smaller deployment into another model. Choose the model ID matching the successful direct chat. If the endpoint accepts `high` instead of `xhigh`, set **HIGH_REASONING_EFFORT** to `high`. The endpoint must support the requested parameter. Open WebUI, a proxy or the provider may impose its own timeouts or token limits.

**High** ranks slides once and reads one candidate at a time. By default it can check up to three. It moves on when the model signals insufficient evidence or reports a recognized visibility problem. It stops on an answer, an error or the shared deadline. **HIGH_MAX_SLIDES** allows one through five and **HIGH_TIMEOUT_SECONDS** controls the overall High vision budget. A confident but incorrect answer can still stop the search. High considers candidates independently. For a comparison that needs both sources in one prompt, pin both slides and leave **SINGLE_IMAGE** off.

**Search without answering.** Send `Search: Where does Saffron route a label mismatch at Canyon depot?` to see up to five candidates, text excerpts and each retrieval channel's rank. Rank 1 is the best match for that channel. These are rankings, not confidence estimates. The command can call the query embedder once. It sends no slide to the vision model. `List decks` reports whether the package includes image vectors.

**Isolate a reading failure.** Send `High: In routing.pptx slide 2, where does Saffron route a label mismatch?`. A pinned slide skips search and stays fixed, even if the model abstains. In a single-slide read Slide Pilot appends the source itself. For a two-slide answer the model must cite valid source IDs. The inspection details report the candidate order, requested effort and elapsed time. They do not expose private model reasoning.

## Update an existing Slide Pilot Function

If you already have a 1.5.x or 1.6.x package and your slides have not changed, update `package_model.py`, `pipe.py` and `slide_core.py` together. Run the following from the project directory, substituting your actual package filename.

```sh
python3 package_model.py --refresh data/packages/slide_pilot_vision.py
```

This uses only the Python standard library. It reuses the exact slide snapshot and vectors without contacting either model or starting Docker. The existing package stays unchanged. In **Admin Panel → Functions**, disable the existing Function, replace its code with the contents of `data/packages/slide_pilot_vision.updated.py`, save, check Valves and access, and enable it. Keep both files private. Reimporting the old JSON would restore the old code.

For version 1.6.0 keep your access list and embedding ID. Check **VISION_MODEL** against the successful chat deployment. Set **TOP_SLIDES** to 1 and **VISION_MAX_TOKENS** to 0 to start with the provider's token defaults. An existing saved limit like 131072 will otherwise still be requested. Use `Check vision settings` as an approved administrator to verify the version. The 30-second zoom deadline only applies to the inspection and manual view commands.

Before updating you can compare the exact packaged image with the image used in another approved chat. Substitute your original package path and deck name.

```sh
python3 package_model.py --extract data/packages/slide_pilot_vision.py --deck "YourDeck.pptx" --slide 2
```

This copies one stored lossless WebP into a new private file alongside the package. No code from the original Function runs. Use the same question in both chats. If the exported image is already missing content or connector detail, compare the render against a native PowerPoint export before changing retrieval.

## Try it with seven sample slides

1. Download [slide_pilot_demo.json](dist/slide_pilot_demo.json) using **Download raw file** and transfer it to the computer with an admin browser session. Only the two synthetic decks are included. The demo needs no Docker build or embedding endpoint.
2. Check that **Admin Panel → Functions** is available. Open the menu beside **Create**, choose **Import JSON** and select the file. Functions run Python on the server. Review the source before accepting the warning. This package starts disabled. If the UI reports success but does not update, reload Functions and look for **Slide Pilot Demo** before retrying.
3. Open the Function's **Valves** gear. Set `VISION_MODEL` to the exact ID of the server's approved vision model. Leave `EMBED_MODEL` and `ALLOWED_USERS` empty for now. Save and enable the Function. Refresh the model list.
4. Open **Admin Panel → Settings → Models → Slide Pilot Demo → Edit → Access**. Choose **Private**. Remove any broad grants, then select **Add Access** and grant **Read** to specific users or a group. Save with **Save & Update**. After adding grants the list may show **Shared**. Check [per-model access settings](https://docs.openwebui.com/features/models/model-settings/) instead of relying on hiding a model.
5. Return to **Functions → Slide Pilot Demo → Valves**. Set `ALLOWED_USERS` to comma-separated Open WebUI account IDs, including your own. Trusted, verified account email addresses also work, for example `alice@example.org,bob@example.org`. Save. Use stable IDs if email addresses can change or registration is open. Users need access to the underlying vision model too.
6. Start a new chat, pick **Slide Pilot Demo** and send `List decks`. Expect seven slides across `flows.pptx` and `routing.pptx`. This checks access and the package without calling either model. Then try `In routing.pptx slide 2, where does Saffron route a label mismatch?` Look for **Juniper (S-233)** and a citation to slide 2. Repeat without the filename and slide number to test retrieval. See [more evaluation cases](EVALUATION.md).

Tested on Open WebUI v0.13.4-slim using simulated upstream model responses. Other releases may change the UI or internal Python APIs. In that version the browser console sometimes reported `f.set is not a function` after a successful import. Reloading showed the saved Function.

## Optional model-directed zoom

Use `Inspect: In routing.pptx slide 2, where does Saffron route a label mismatch?` to opt into the earlier zoom workflow. With **AUTO_ZOOM** enabled it starts with an overview and can request a crop. On a normal zoom the model sees both the overview and the latest crop. If it reports a cutoff, Slide Pilot can widen the rectangle from the original pixels. Normal Low, Medium and High questions bypass this loop.

In `Inspect:` mode, **SINGLE_IMAGE** replaces the overview with the crop for endpoints accepting only one image. `Zoom:`, `Crop …:` and `Overview:` are single-call diagnostics. All of these modes use their own 30-second cap. The older **LOW_REASONING** Valve applies only to these modes.

**What users see.** The [live status](docs/zoom-live.png) shows search, reading and each zoom in the current chat. Expand [Slide inspection details](docs/zoom-details.png) beneath the answer to see which regions the model inspected. The screenshots show a real Open WebUI session with a simulated provider. Slide Pilot runs the zoom tool inside the Pipe and reports it through [Open WebUI status events](https://docs.openwebui.com/features/extensibility/plugin/development/reserved-args/). It needs no additional Open WebUI Tool or MCP server. A client without a live event connection still receives the final inspection details.

**Repackage changed slides.** Keep your working Dockerfile, `pilot.sh`, `.env`, `decks/` and `data/`. Rerun your existing packaging command with the **same ID**. For example, if your current ID is `slide_pilot_vision`, run the following.

```sh
sh package.sh --hybrid --id slide_pilot_vision --name "Slide Pilot Vision"
```

The packager reuses cached renders and embeddings when the deck, settings and package ID are unchanged. Missing caches or changed inputs can require fresh provider calls. In **Admin Panel → Functions**, disable the existing Function, replace its code with the contents of `data/packages/slide_pilot_vision.py`, save, review Valves and private access, then enable it. Substitute your own ID in the filename. Start a new chat.

### Verify visual tool use

Use a real filename and slide number from `List decks`. Try `Inspect: In routing.pptx slide 2, use zoom_slide to enlarge the area around Saffron before answering. Where does a label mismatch go?` A pinned question bypasses search. Look for a zoom event and check the region in **Slide inspection details**. Keep the `Inspect:` prefix and remove the explicit zoom request to test tool selection.

| What you see | What happened |
|---|---|
| Zoomed (native tool) | The provider returned a function call. The Pipe cropped the selected pixels and supplied them to the next vision request. |
| Zoomed (JSON) | The model requested a crop through a structured reply. The Pipe used the same local crop operation. |
| Widened view | A previous crop cut off relevant detail. The Pipe requested a larger area from the original slide. |
| Single crop | The Pipe used an explicit rectangle, matched labels in the question or the central region. Check the bounds to see which parts of the slide were included. |
| Checked overlapping views | The model reported unreadable detail without choosing a region. The Pipe tried one final read using overlapping halves. |
| No zoom shown | The model answered or abstained without requesting a crop. Check **AUTO_ZOOM** if you expected one. |

- **Cost.** The model can finish immediately or inspect up to **MAX_ZOOMS** regions (default 10). Each question has one initial vision call and up to ten follow-ups, including retries. Zoom does not repeat search. Older crops drop out of the image payload. A native batch can contain two rectangles, and a comparison can include two overviews, for up to four images per request.
- **Time limit.** Each automatic crop and its vision call share a 30-second budget. Lower `VISION_TIMEOUT_SECONDS` to shorten it. An older value of 0 or over 30 uses 30 seconds. A timeout stops inspection. A full run can spend up to 5 minutes 30 seconds on vision calls. Loading, retrieval and network overhead are separate. The provider may continue processing after cancellation.
- **Gateway compatibility.** The default **NATIVE_TOOLS** offers an OpenAI-compatible function. Disable it to request zoom through JSON from the start. If a provider rejects a tool format or returns an unclassified HTTP 400 or 422, the Pipe can retry in JSON mode and then without zoom instructions within the configured call limit. Known authentication, permission, filtering, image size and context errors stop immediately.
- **Coordinates.** The model specifies `view` (`S1`, `S2` or an earlier `Z1`) and `box` (left, top, right, bottom, as percentages of that view). The inspection details always report percentages of the full slide. The Pipe rejects unknown views, out-of-bounds boxes, tiny or repeated crops, and arbitrary tool names. It accepts no paths, URLs or code.
- **Limits.** Enlarging a crop can preserve detail lost in the overview. It cannot recover detail missing from the stored 2400-pixel render. A model can still select the wrong area or answer incorrectly without zooming. Verify important claims against the original. See [evaluation cases](EVALUATION.md).

### Manual controls

| Prompt | Effect |
|---|---|
| `Overview: In routing.pptx slide 2, where does Saffron route a label mismatch?` | One overview of the specified slide and one vision request. No search, extra crops, tool fields or zoom instructions. |
| `Zoom: In routing.pptx slide 2, where does Saffron route a label mismatch?` | One request with a single focused crop in single-image mode. Otherwise sends an overview plus two overlapping halves together. |
| `Crop 20,10,70,90: In routing.pptx slide 2, what is visible?` | One explicit crop in both modes. Supply left, top, right and bottom as whole percentages. |
| `Keywords: At Canyon depot, where does Saffron route a label mismatch?` | Skips query embedding for a whole-slide read at the user's selected effort. |
| `Show connections in routing.pptx slide 2 for Saffron` | Only this explicit diagnostic displays native PowerPoint connector candidates. It uses neither model. Geometry matches are partial and require verification. The bar classifier has been removed. |

### If the title works but a harder question fails

1. Check the installed version at the top of **Admin Panel → Functions → Slide Pilot → Edit**. A reasoning-only error without `finish_reason` suggests an older Function. Use the [code-only refresh](#update-an-existing-slide-pilot-function) above to keep the slide snapshot.
2. Open **Functions → Slide Pilot → Valves**. The standalone client read `MAX_TOKENS` from its local `.env`. The imported Function uses **VISION_MAX_TOKENS** for each vision request, including zooms. New installations default to `0`, which omits the field. To compare with a direct API call that worked with `50000`, set the Valve to `50000` if this endpoint supports that budget. Save and reopen the Valves. A saved Valve survives Function edits and can overwrite a number added to the initial payload in `read_slides`.
3. An allowlisted administrator can send **`Check vision settings`** in a fresh chat. It reports the loaded version, Function settings and the registered vision model's saved token limits. It flags stop, reasoning, template and system settings without printing their contents. The Pipe opens no slides and calls neither model for this command. It cannot see gateway limits or the final request on the wire.
4. If a saved limit looks unexpected, inspect **Admin Panel → Settings → Models → the underlying vision model → Edit**. Review advanced and custom parameters with the server owner before changing shared settings. In a test on Open WebUI v0.13.4 with an OpenAI-compatible mock endpoint, an explicit `max_tokens=50000` took precedence over the same field saved on the model. A saved custom `max_completion_tokens=4096` caused the endpoint to receive `max_tokens=4096`. [Parameter translation depends on the connection and model ID](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible/).
5. Run `Overview: In YourDeck.pptx slide 2, <same question>` with the actual file and slide. The error's `requested max_tokens` is what Slide Pilot handed to Open WebUI. Completion and reasoning counts appear only when supplied by the provider.

- **finish_reason=length** means the provider reported truncation. Try `16384` if the service supports it and the context has room for the images and answer. If the gateway rejects the larger request, lower the limit.
- **finish_reason=stop** with no final text does not establish a token shortage. Check the provider's chat template, reasoning parser and stop settings. **LOW_REASONING** is off by default. Enable it only for a vision endpoint that accepts `reasoning_effort=low`.
- In `Inspect:` mode with **AUTO_ZOOM** enabled, a reasoning-only response can trigger one concise retry without tools. If that response reports illegible details, the Function can use a remaining request for a crop. The Pipe keeps private reasoning out of the retry and the chat. `JSON zoom` in an error describes the request format. Look for `Zoomed (JSON)`, `Single crop` or `Checked overlapping views` to verify an actual crop. `Overview:`, `Zoom:` and `Crop …:` stay single-request checks.

First compare a pinned `High:` read and the exported WebP in a known working chat. Compare the same question without pinning using `Search:` to diagnose candidate ranking. `Overview:` tests a smaller image with the separate inspection timeout and effort settings. Share only diagnostic fields when troubleshooting.

## Keep the slides private

- **Both controls matter.** Open WebUI manages visibility and access to the model. The Pipe checks the signed-in account supplied by Open WebUI on every call, including `List decks`. An empty allowlist denies everyone, including admins using chat. No wildcard, group name or display name is accepted by the Pipe. If sharing with a group, list each approved member in the Valve too. Update both controls when membership changes.
- Verify with a regular approved account and a separate unapproved account. The latter should have no access to the model. If accidentally granted model access, it should still receive **Access denied** from the Pipe. To suspend all Pipe responses, clear `ALLOWED_USERS` and save.
- **Trust the server administrators.** Anyone who can read Function code, history, exports or server backups can recover slide contents. Compression provides no encryption. Open WebUI can expose Function names and descriptions to other signed-in users, so avoid sensitive identifiers in those fields. Protect the JSON, generated Python, local cache and chat history as carefully as the original decks. Revocation cannot recall copied answers. Avoid sharing chats outside the audience.
- Every approved user can query **every slide in the package**. For another audience, put only their approved decks in `decks/`, choose a separate ID and display name, and repeat the access setup. A different ID alone does not filter the files.
- The Pipe has no direct telemetry client or independent API keys. It routes the question and selected images through Open WebUI to the configured vision model and optionally sends the search question to an embedding model. Verify that these providers, server logging, plugins, chat sharing, telemetry settings and outbound network controls meet your site's requirements. Importing the Function does not change server-wide settings.

## Package your own PowerPoints and PDFs

On the preparation machine, keep your working Dockerfile, `pilot.sh` and local image. The new `package.sh` mounts the current Python files into the existing image. Set `SLIDE_PILOT_IMAGE` in your shell if its tag differs from `localhost/slide-pilot:latest`. Set `ENGINE=podman` if needed. See [build instructions](BUILD.md) for a fresh image, RHEL 9, a private redhat.repo and pip certificates.

1. Place only the intended, trusted `.pptx` and `.pdf` files directly in `decks/`. Wait for transfers to finish. The folder is scanned without subdirectories. Hidden PowerPoint slides are skipped.
2. Run the following in the project directory, one build at a time per ID.

```sh
sh package.sh
```

3. Transfer **`data/packages/slide_pilot.json`** and follow the same import and access steps for **Slide Pilot**. The adjacent `.py` file contains the exact Function source for review. Keep private builds under `data/`, outside version control.
4. For updates, rerun the command, disable the existing Function, replace its entire editor contents with the newly generated `.py` and save. Verify its Valves and access settings before resuming use. Changes to `decks/` do not reach Open WebUI until the updated package is installed.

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

1. Import `data/packages/slide_pilot_vision.json` using the access steps above. Your existing keyword model stays in place.
2. Register the same embedding model in a server-managed [OpenAI-compatible connection](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible/) in Open WebUI. Use the provider base ending in `/v1`. For vLLM v2 the Pipe derives the sibling `/v2/embed` URL on that connection and uses its credentials. A custom packaging `EMBED_URL` stays local and cannot reroute queries on the WebUI server. Verify that the WebUI server trusts the provider's CA.
3. Set the Function's `EMBED_MODEL` to the registered model ID, including a WebUI connection prefix if applicable. Keep the vision model and allowlist configured. Grant approved users access to both models. No change to global Documents settings is needed.
4. `List decks` confirms the package contains image vectors when hybrid search is enabled. It makes no embedding call. Ask an ordinary question **without a slide number**. Look for **Hybrid search used text and slide image vectors.** If the query call fails, the Pipe reports the fallback and uses keywords. A blank `EMBED_MODEL` always uses keywords.

## How it works and limits

LibreOffice renders PowerPoints during packaging. Native text, OCR labels and coordinates, lossless WebP slide images and optional vectors are saved together. The generated Function combines [pipe.py](pipe.py) and [slide_core.py](slide_core.py) with a compressed data literal. Open WebUI needs Pillow with WebP support, SQLite FTS5 and the built-in Function APIs. There is no runtime PowerPoint conversion, OCR service or tool server.

The Pipe uses the last user message. It searches with BM25 and optional vector similarity, then sends the highest-ranked slide by default. For Low, Medium and Inspect, `TOP_SLIDES` selects one or two slides with `SINGLE_IMAGE` off. Unpinned High uses its own candidate limit. Explicit slide numbers bypass search, including embeddings. To compare two slides, turn off `SINGLE_IMAGE` and try `Compare the arrows on slides 2 and 3 in flows.pptx`. A valid citation indicates which slide was supplied. Verify the answer against the original diagram.

Start with a small collection. The full snapshot lives in Function source and is decoded in server memory. Large decks may hit browser, proxy, database or memory limits. For an unlabeled diagram or a keyword miss, ask by exact filename and slide number. If `List decks` works but visual reading fails, check the exact vision model ID, user access and multimodal input support. The existing server must be able to reach that model.
