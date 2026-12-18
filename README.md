# Slide Pilot for Open WebUI

Slide Pilot appears in your existing Open WebUI model picker as a [Pipe Function](https://docs.openwebui.com/reference/plugins/functions/). It uses a vision model already connected to that server, such as Inkling 2 Mini. One JSON file contains the Python Function and a snapshot of the slides. No separate Slide Pilot server, UI, port or model weights are needed.

## Try it with seven sample slides

1. Download [slide_pilot_demo.json](dist/slide_pilot_demo.json) using **Download raw file** and transfer it to the computer with an admin browser session. Only the two synthetic decks are included. The demo needs no Docker build or embedding endpoint.
2. Check that **Admin Panel → Functions** is available. Open the menu beside **Create**, choose **Import JSON** and select the file. Functions run Python on the server. Review the source before accepting the warning. This package starts disabled. If the UI reports success but does not update, reload Functions and look for **Slide Pilot Demo** before retrying.
3. Open the Function's **Valves** gear. Set `VISION_MODEL` to the exact ID of the server's approved vision model. Leave `EMBED_MODEL` and `ALLOWED_USERS` empty for now. Save and enable the Function. Refresh the model list.
4. Open **Admin Panel → Settings → Models → Slide Pilot Demo → Edit → Access**. Choose **Private**. Remove any broad grants, then select **Add Access** and grant **Read** to specific users or a group. Save with **Save & Update**. After adding grants the list may show **Shared**. Check [per-model access settings](https://docs.openwebui.com/features/models/model-settings/) instead of relying on hiding a model.
5. Return to **Functions → Slide Pilot Demo → Valves**. Set `ALLOWED_USERS` to comma-separated Open WebUI account IDs, including your own. Trusted, verified account email addresses also work, for example `alice@example.org,bob@example.org`. Save. Use stable IDs if email addresses can change or registration is open. Users need access to the underlying vision model too.
6. Start a new chat, pick **Slide Pilot Demo** and send `List decks`. Expect seven slides across `flows.pptx` and `routing.pptx`. This checks access and the package without calling either model. Then try `In routing.pptx slide 2, where does Saffron route a label mismatch?` Look for **Juniper (S-233)** and a citation to slide 2. Repeat without the filename and slide number to test retrieval. See [more evaluation cases](EVALUATION.md).

Tested on Open WebUI v0.13.4-slim using simulated upstream model responses. Other releases may change the UI or internal Python APIs. In that version the browser console sometimes reported `f.set is not a function` after a successful import. Reloading showed the saved Function.

## Read diagrams with thin or multi-piece arrows

Ask the question normally. The Open WebUI Pipe uses focused crops and up to 12 connector records per slide on the first read. With **AUTO_ZOOM** enabled (the default), the model can request a closer look. The Pipe also recognizes common readability complaints such as “thin connector lines are not clearly readable.” This signal can miss uncertainty or trigger a retry unnecessarily. It cannot detect a confidently wrong answer.

When visual detail is unclear the Pipe makes **at most one additional vision call**. It reuses the same slides and citation numbers, supplies overlapping views and expands the connector list to up to 30 records per reviewed slide. The second call contains at most four images. It does not repeat embedding search. The response says which sources received enlarged views. When the result is still inconclusive, the Pipe shows the inspected slides, relevant paths among the top three records and matching bar positions among the top 30. Check geometry candidates against the original.

A missing fact or disagreement alone does not request a closer look. Disable **AUTO_ZOOM** in the Function's Valves to cap normal questions at one vision call. The explicit commands below remain available for troubleshooting.

To update an existing installation, copy the updated packaging files, including `connectors.py`, into the project. Keep your Dockerfile, `pilot.sh`, `.env`, `decks/` and `data/`. Rerun the same packaging command with the **same ID**. For example, if your original ID was `slide_pilot_vision`, run the following.

```sh
sh package.sh --hybrid --id slide_pilot_vision --name "Slide Pilot Vision"
```

The packager reads the original PPTX objects again and reuses cached renders and embeddings when the deck, settings and package ID are unchanged. A missing cache or changed input can require fresh provider calls. In **Admin Panel → Functions**, disable the existing Function, replace its code with the contents of `data/packages/slide_pilot_vision.py`, save, check Valves and private access, then enable it. Use your own ID for the filename.

Test with the following prompts, substituting the exact filename, slide number and labels from your presentation.

| Prompt | What it checks |
|---|---|
| `Show connections in routing.pptx slide 2 for Saffron` | Lists up to 30 paths and bar positions from the package, prioritizing named labels. Slide Pilot calls neither model. |
| `In routing.pptx slide 2, where does Saffron route a label mismatch?` | Bypasses search, sends the overview and a focused detail where possible, and includes up to 12 connector records for the vision model. |
| `Zoom: In routing.pptx slide 2, where does Saffron route a label mismatch?` | Sends an overview and two overlapping crops of one slide, even if no labels matched. This uses three images in one vision call. |
| `Keywords: At Canyon depot, where does Saffron route a label mismatch?` | Skips the query embedding for this turn. Repeat without the prefix to compare the slides selected by hybrid search. |

[See the actual close-up supplied to the vision model in a three-segment test](docs/connector-detail.png). This test uses a modified synthetic diagram with the same labels as the demo.

**How to interpret the report**

An **Attached** record uses [PowerPoint start](https://learn.microsoft.com/en-us/dotnet/api/documentformat.openxml.drawing.startconnection) and [end](https://learn.microsoft.com/en-us/dotnet/api/documentformat.openxml.drawing.endconnection) references to two labeled objects. A **Geometry candidate** is a hypothesis. The packager checks for nearby endpoints and traces unambiguous chains of straight pieces, including pieces drawn in reverse. It can recognize separate, aligned triangular tips. The extractor keeps interior crossings separate and leaves ambiguous joins unresolved. Without an identifiable arrowhead the line has no known direction. A connection alone does not establish what the relationship means.

Use the original PPTX for editable shapes. Flattened pictures, PDFs, freeforms, wide gaps, unlabeled endpoints and some group layouts may provide only visual evidence. The report is partial. Confirm candidate paths against the original diagram, especially when there are overlapping lines. If Inkling abstains, the response includes the filenames and slide numbers it inspected.

### Match elements to segments of a bar

Ask normally, for example `In handoffs.pptx slide 1, which segment of the bar does each component connect to?` The Pipe automatically supplies bar positions to the vision model when available. Slide Pilot computes them during packaging without additional model calls. Extraction totals stay out of the vision prompt.

- For a long horizontal or vertical rectangle, Slide Pilot looks for straight dividers across the bar or separate labels overlaid on it. It traces pieces of a line to the edge, even without an arrowhead or an explicit binding.
- **Bar position** gives the endpoint as a percentage of the bar's length from the left or top. Detected dividers define the numbered intervals, which can have different widths. A line at a divider stays unassigned. With labels alone, the report marks alignment and leaves the interval unknown.
- Use `Show connections in handoffs.pptx slide 1` to see measurements directly. The packaging log also gives totals across the package when native lines are present. If the report shows no bar positions, check whether the bar and lines are editable shapes. Very short bars, wide gaps, branches, rotated shapes, labels embedded in one text box and incomplete dividers can prevent or distort matches.

**Optional check.** [handoffs.pptx](tests/handoffs.pptx) is an editable synthetic test slide. It stays out of your package unless you copy it into `decks/` before packaging. It has 15 connector pieces and four dividers. Expect five bar positions. Alder reaches Build at 30%, Birch reaches Design at 7%, Dahlia reaches Release at 92.5% and Elm reaches Review at 71.5%. Cedar ends at the 40% divider between Build and Test and should remain unassigned.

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

The Pipe uses the last user message. It searches with BM25 and optional vector similarity, then sends up to two overviews and targeted crops in the first vision request. Set `TOP_SLIDES` to 1 to reduce input size. Explicit slide numbers bypass search, including embeddings. To compare two slides try `Compare the arrows on slides 2 and 3 in flows.pptx`. A valid citation indicates which slide was supplied. Verify the answer against the original diagram.

Start with a small collection. The full snapshot lives in Function source and is decoded in server memory. Large decks may hit browser, proxy, database or memory limits. For an unlabeled diagram or a keyword miss, ask by exact filename and slide number. If `List decks` works but visual reading fails, check the exact vision model ID, user access and multimodal input support. The existing server must be able to reach that model.
