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

Keep keyword search until the embedding gateway can return a vector. A successful chat call does not establish permission to use the embeddings route.

1. On the preparation machine, copy `.env.example` to `.env` if needed. Configure `EMBED_BASE` with the API prefix, `EMBED_MODEL`, `EMBED_KEY` with the raw bearer token and the provider's `EMBED_STYLE`. Alternatively set `EMBED_URL` to the exact vector route provided by the gateway owner. `EMBED_USE_CHAT_KEY=1` explicitly shares `CHAT_KEY` on the same origin only. The endpoint CA goes in `certs/model-ca.pem`, separate from the pip build CA.
2. Run `sh package.sh --hybrid`. This enables network access for embedding slide text and optionally images if the gateway supports NIM multimodal embeddings. Model credentials and endpoint settings stay on the preparation machine.
3. On the Open WebUI server, the same embedding model must be registered with an approved OpenAI-compatible connection that supports embeddings. Set the Function's `EMBED_MODEL` to its WebUI model ID and give intended users access to it. Configure provider credentials and TLS trust on that server separately. A custom packaging URL cannot change Open WebUI's own provider routes.
4. Check `List decks` and then ask an unpinned question. Hybrid search combines keyword and vector ranks. If the runtime embedding call fails, the Pipe reports the fallback and uses keywords. A blank `EMBED_MODEL` always uses keywords. A failed hybrid build requires fixing the gateway or rerunning `sh package.sh` without the flag.

## How it works and limits

LibreOffice renders PowerPoints during packaging. Native text, OCR labels and coordinates, lossless WebP slide images and optional vectors are saved together. The generated Function combines [pipe.py](pipe.py) and [slide_core.py](slide_core.py) with a compressed data literal. Open WebUI needs Pillow with WebP support, SQLite FTS5 and the built-in Function APIs. There is no runtime PowerPoint conversion, OCR service or tool server.

The Pipe uses the last user message. It searches with BM25 and optional vector similarity, then sends up to two overviews and targeted crops in one vision request. Set `TOP_SLIDES` to 1 to reduce input size. Explicit slide numbers bypass search, including embeddings. To compare two slides try `Compare the arrows on slides 2 and 3 in flows.pptx`. A valid citation indicates which slide was supplied. Verify the answer against the original diagram.

Start with a small collection. The full snapshot lives in Function source and is decoded in server memory. Large decks may hit browser, proxy, database or memory limits. For an unlabeled diagram or a keyword miss, ask by exact filename and slide number. If `List decks` works but visual reading fails, check the exact vision model ID, user access and multimodal input support. The existing server must be able to reach that model.
