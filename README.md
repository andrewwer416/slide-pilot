# Slide Pilot 2.0 for Open WebUI

Slide Pilot adds one [Pipe Function](https://docs.openwebui.com/reference/plugins/functions/) to your existing model picker. It searches packaged PowerPoints and PDFs and sends complete slide images to the vision model already connected to Open WebUI. One Function holds the library and all three effort levels. You can run it without a separate Slide Pilot server.

## Choose an effort level

Select **Slide Pilot** alone. Click the [Valves button beside the plus sign](docs/selector.png) in the message box. Choose **Effort** and **Save**. Open WebUI remembers the selection for your account. To change it for just one question, begin your message with `Low:`, `Medium:` or `High:`.

![Open WebUI Valves dialog showing the Effort dropdown](docs/effort.png)

| Effort | Good for | Vision budget | Automatic reading |
|---|---|---|---|
| Low | A title or a simple lookup | 30 seconds | First result |
| Medium | A closer read of a single slide | 3 minutes | First result |
| High (default) | Dense diagrams or an uncertain match | 15 minutes total | Up to three results, one at a time |

High ranks the slides once. It checks the next result when the model signals insufficient evidence or reports a recognized visibility problem. It stops on an answer, provider error or timeout. A confident mistake can still stop the search early. Pinning one or two slides skips retrieval and keeps the model on those slides at every effort level.

One line shows the current step and total elapsed minutes and seconds. It updates each second, keeps counting across candidates and disappears when the answer arrives. Expand the effort and duration below the answer for retrieval details. Live updates require an Open WebUI event connection.

![Timer during the second candidate in a simulated Open WebUI chat](docs/timer.png)

If the Valves button is missing, check [Allow Chat Controls and Allow Chat Valves](https://docs.openwebui.com/features/authentication-access/rbac/permissions/) with the administrator. The [custom model controls menu and slider](https://docs.openwebui.com/features/models/) require a server-managed provider model. Slide Pilot uses [UserValves](https://docs.openwebui.com/reference/plugins/arguments-and-valves/) so users can share one Pipe and one copy of the slides.

## Upgrade from 1.5 or 1.6

For unchanged slides, use the 2.0 versions of `package_model.py`, `pipe.py` and `slide_core.py` together. Run the following with the path to your existing package. A packaged `.json` works too.

```sh
python3 package_model.py --refresh data/packages/slide_pilot_vision.py
```

1. Keep your original file as a backup. The command writes `data/packages/slide_pilot_vision.updated.py` alongside it using only the Python standard library. It reuses the exact snapshot, so large files remain large. It makes no model calls.
2. In **Admin Panel → Functions**, disable the existing Function, replace its contents with the generated `.updated.py` and save. Keep both files private. Reimporting the old JSON would restore the old code.
3. Verify private access, `ALLOWED_USERS`, `VISION_MODEL` and `EMBED_MODEL`, then enable the Function. Keep the token and effort settings from your successful test. Start a new chat and send `Check vision settings` as an approved administrator. Look for **Slide Pilot 2.0.0**.
4. Try your original question at High. For different slides, rerun your original packaging command with the same ID using the updated project files. The packager reuses cached renders and embeddings when inputs and settings match.

Version 2.0 removes the zoom and crop tools, connector guesses, manual view commands and their settings. Previous `TOP_SLIDES` and `SINGLE_IMAGE` values are ignored. To compare slides, ask for both by number. Old geometry in refreshed snapshots is ignored. New packages omit it.

## Questions to try

| Message | What it checks |
|---|---|
| `List decks` | Shows the available decks and whether hybrid search includes slide image vectors. Calls neither model. |
| `Search: Where does Saffron route a label mismatch at Canyon depot?` | Shows up to five candidates and their keyword, identifier, text and image ranks where available. Uses at most one query embedding and no vision call. |
| `High: Where does Saffron route a label mismatch at Canyon depot?` | Searches once and reads each candidate independently until the model answers or reaches the configured limit. |
| `Low: In routing.pptx slide 2, what is the title?` | Reads the specified slide directly. |
| `Compare the arrows on slides 2 and 3 in flows.pptx` | Sends two full slides together. The provider must accept two images. |
| `Keywords: Where is Juniper?` | Skips the query embedding for this turn. |

## Try it with seven sample slides

1. Download [slide_pilot_demo.json](dist/slide_pilot_demo.json) using **Download raw file** and transfer it to the computer with an admin browser session. Only the two synthetic decks are included. The demo needs no Docker build or embedding endpoint.
2. Check that **Admin Panel → Functions** is available. Open the menu beside **Create**, choose **Import JSON** and select the file. Functions run Python on the server. Review the source before accepting the warning. This package starts disabled. If the UI reports success but does not update, reload Functions and look for **Slide Pilot Demo** before retrying.
3. Open the Function's **Valves** gear. Set `VISION_MODEL` to the exact ID of the server's approved vision model. Leave `EMBED_MODEL` and `ALLOWED_USERS` empty for now. Save and enable the Function. Refresh the model list.
4. Open **Admin Panel → Settings → Models → Slide Pilot Demo → Edit → Access**. Choose **Private**. Remove any broad grants, then select **Add Access** and grant **Read** to specific users or a group. Save with **Save & Update**. After adding grants the list may show **Shared**. Check [per-model access settings](https://docs.openwebui.com/features/models/model-settings/) instead of relying on hiding a model.
5. Return to **Functions → Slide Pilot Demo → Valves**. Set `ALLOWED_USERS` to comma-separated Open WebUI account IDs, including your own. Trusted, verified account email addresses also work, for example `alice@example.org,bob@example.org`. Save. Use stable IDs if email addresses can change or registration is open. Users need access to the underlying vision model too.
6. Start a new chat, pick **Slide Pilot Demo** and send `List decks`. Expect seven slides across `flows.pptx` and `routing.pptx`. This checks access and the package without calling either model. Then try `In routing.pptx slide 2, where does Saffron route a label mismatch?` Look for **Juniper (S-233)** and a citation to slide 2. Repeat without the filename and slide number to test retrieval. See [more evaluation cases](EVALUATION.md).

Tested on Open WebUI v0.13.4-slim using simulated upstream model responses. Other releases may change the UI or internal Python APIs. In that version the browser console sometimes reported `f.set is not a function` after a successful import. Reloading showed the saved Function.

## Vision settings and troubleshooting

- `VISION_MODEL` selects the registered deployment. Low and Medium request `reasoning_effort=low` and `medium`. High requests `xhigh` by default. If your provider only accepts `high`, set `HIGH_REASONING_EFFORT` to `high`. All three levels use the same model.
- `HIGH_MAX_SLIDES` accepts 1 through 5 and defaults to 3. `HIGH_TIMEOUT_SECONDS` defaults to 900, shared across candidates. An intervening proxy or the provider can end the request sooner.
- `VISION_MAX_TOKENS=0` leaves the token budget to the provider. Open WebUI may retain older saved values. `Check vision settings` reports limits and conflicting model settings to approved administrators without printing prompts or credentials. A response with `finish_reason=length` indicates truncation. A response with `finish_reason=stop` and no final answer can also indicate a chat template or reasoning parser issue.
- If search succeeds but the diagram remains unclear, try the same question on a pinned slide. To compare the packaged image with the original, use the command below. It copies the stored WebP into a new private file beside the package. Inspect it locally or in another approved vision chat.

```sh
python3 package_model.py --extract data/packages/slide_pilot_vision.py --deck "YourDeck.pptx" --slide 2
```

## Keep the slides private

- **Both controls matter.** Open WebUI manages visibility and access to the model. The Pipe checks the signed-in account supplied by Open WebUI on every call, including `List decks`. An empty allowlist denies everyone, including admins using chat. No wildcard, group name or display name is accepted by the Pipe. If sharing with a group, list each approved member in the Valve too. Update both controls when membership changes.
- Verify with a regular approved account and a separate unapproved account. The latter should have no access to the model. If accidentally granted model access, it should still receive **Access denied** from the Pipe. To suspend all Pipe responses, clear `ALLOWED_USERS` and save.
- **Trust the server administrators.** Anyone who can read Function code, history, exports or server backups can recover slide contents. Compression provides no encryption. Open WebUI can expose Function names and descriptions to other signed-in users, so avoid sensitive identifiers in those fields. Protect the JSON, generated Python, local cache and chat history as carefully as the original decks. Revocation cannot recall copied answers. Avoid sharing chats outside the audience.
- Every approved user can query **every slide in the package**. For another audience, put only their approved decks in `decks/`, choose a separate ID and display name, and repeat the access setup. A different ID alone does not filter the files.
- The Pipe has no direct telemetry client or independent API keys. It routes the question and selected images through Open WebUI to the configured vision model and optionally sends the search question to an embedding model. Verify that these providers, server logging, plugins, chat sharing, telemetry settings and outbound network controls meet your site's requirements. Importing the Function does not change server-wide settings.

## Package your own PowerPoints and PDFs

On the preparation machine, keep your working Dockerfile, `pilot.sh` and local image. The `package.sh` script mounts the current Python files into the existing image. Set `SLIDE_PILOT_IMAGE` in your shell if its tag differs from `localhost/slide-pilot:latest`. Set `ENGINE=podman` if needed. See [build instructions](BUILD.md) for a fresh image, RHEL 9, a private redhat.repo and pip certificates.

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
4. `List decks` confirms the package contains image vectors when hybrid search is enabled. It makes no embedding call. Ask an ordinary question **without a slide number**. Expand the effort summary below the answer and look for **Hybrid search used text and slide image vectors.** If the query call fails, the Pipe reports the fallback and uses keywords. A blank `EMBED_MODEL` always uses keywords.

## How it works and limits

LibreOffice renders PowerPoints during packaging. Native text, OCR text, lossless WebP slide images and optional vectors are saved together. The generated Function combines [pipe.py](pipe.py) and [slide_core.py](slide_core.py) with a compressed data literal. Open WebUI needs Pillow with WebP support, SQLite FTS5 and the built-in Function APIs. There is no runtime PowerPoint conversion, OCR service or tool server.

The Pipe uses the last user message. It combines BM25, identifier matches and optional text and image vector ranks. The vision model receives the complete stored image for each slide it reads. A provider may rescale it. A valid citation indicates which slide was supplied. Verify the answer against the original diagram.

Start with a small collection. The full snapshot lives in Function source and is decoded in server memory. Large decks may hit browser, proxy, database or memory limits. For an unlabeled diagram or a keyword miss, ask by exact filename and slide number. If `List decks` works but visual reading fails, check the exact vision model ID, user access and multimodal input support. The existing server must be able to reach that model.
