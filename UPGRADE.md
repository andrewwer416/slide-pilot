# Upgrade a Slide Pilot installation

**Slide Pilot Match 0.2.0rc8** is an add-on. Your original 4.3 or 4.4 Pipe continues to work. Diagram reading becomes automatic in a separate companion when its High reader handles a supported question. The standalone reader and the MCP tools work without WebUI.

## 1. Get the package alongside your checkout

Run this from the **parent** of your current Slide Pilot directory. If you already extracted the ZIP, open the extracted folder and skip the clone.

```sh
git clone --depth 1 --single-branch --branch match-v0.2.0rc8 \
  https://github.com/andrewwer416/slide-pilot.git slide-pilot-match-rc8
cd slide-pilot-match-rc8
python3 checks/check_files.py .
```

Keep your current checkout on its existing branch. The versioned branch contains the standalone deliverable. It does not change main. Your local `Dockerfile`, `docker/system.sh`, `pilot.sh`, environment file and library stay put. There is no stash, rebuild or reindex step for an existing PDF-backed Pipe.

You can stop here to inspect the examples. Open **Start here.html** in a browser from the extracted folder.

## 2. Install in isolation

On Linux or WSL, choose a Python with the venv module. Python 3.10 is the tested version. The pinned NumPy build requires an interpreter before 3.13. Use a separate host for large inference workloads.

```sh
sh upgrade.sh
. .venv-match/bin/activate
```

The script checks the manifest, creates `.venv-match`, installs the wheel and MCP, then verifies both profiles through the CLI and a local MCP client. Four success messages confirm that the reader reproduced the stored observations. The check uses a temporary loopback listener. It never calls a live vision model. The old environment remains available. The script refuses to replace an existing path.

To use a different interpreter or place the environment outside your checkout, use this form **instead** of the preceding two commands.

```sh
PYTHON=python3.10 SLIDE_MATCH_VENV="$HOME/.venvs/slide-match-rc8" sh upgrade.sh
. "$HOME/.venvs/slide-match-rc8/bin/activate"
```

The install uses your configured Python package index. For a disconnected server, supply the dependencies for your OS and Python version through a local wheel mirror with `PIP_NO_INDEX=1` and `PIP_FIND_LINKS`. A different renderer or PNG encoder can break recorded playback. A failed check stops the installer. To rerun the checks once dependencies are in place, activate the environment and run `python -I checks/system_check.py examples --mode both`.

## 3. Choose the integration

### Existing Open WebUI users

1. Keep the original packaged chat Function and its Data Function or library. If you need a new export, use your usual `package.sh` command in your original Slide Pilot checkout. Select the generated **chat Pipe** JSON. The Data Function alone has no reader to upgrade.
2. Install the reader in the environment that executes WebUI Functions. For a custom image, copy only `wheel/` from this download into your own test build context. At the step where the server interpreter is available, use the commands below in a disposable copy of that environment. Validate dependency compatibility before changing production. The standalone environment from step 2 is separate.
3. Make a new companion from the trusted original export. Import the new JSON alongside your existing Pipe and configure the test account and vision model. Keep the old one available for rollback.

For an isolated WebUI server environment, use its own Python from the directory containing `wheel/`.

```sh
python -m pip install --only-binary=:all: -c wheel/versions.txt \
  wheel/slide_pilot_match-0.2.0rc8-py3-none-any.whl
python -m pip check
python -c 'from match_reader.webui import respond, eligible'
```

Back in the activated standalone environment, generate the companion. Choose **one** command per original Pipe. Replace the example input path.

```sh
slide-match-package /path/to/original-chat.json chat-inkling-rc8.json --reader inkling
# Or use Glimmer for that Pipe
slide-match-package /path/to/original-chat.json chat-glimmer-rc8.json --reader glimmer
```

The generator accepts a single supported Pipe export, creates a new ID ending in `_match`, defaults to inactive and non-global, and refuses to overwrite a file. Two variants of the same input have the same ID. Use separate source IDs or separate test instances to operate both variants. Keep generated Functions private. They can contain the actual document library.

* Set `ALLOWED_USERS` to the intended user's ID and choose the exact registered model in `VISION_MODEL` or `HIGH_VISION_MODEL`. Restrict access before activating the Function. The two separate JSONs in `chat/` contain demonstration PDFs and distinct IDs. They can be imported for an example-only trial after reviewing the code.
* Use **High** effort with `EVIDENCE_MODE=Auto`, `HIGH_FULL_PAGE_FIRST` enabled and `RENDER_URL` empty. The companion uses an indexed local PDF and WebUI's model gateway. The reader checks the relevant page, crops labels, measures routes and can recheck uncertain contacts. The usual application handles unrelated searches and comparisons.
* The default protocol is `llama`. If your gateway uses vLLM with structured outputs, append `--protocol vllm` when generating the companion. Confirm the gateway preserves the model-specific parameters. The bundled recorded checks do not exercise your gateway or an NVFP4 server.

### Standalone or remote inference

Use an authorized multimodal endpoint with vision and structured responses. CLI and MCP use the following defaults. No model is downloaded with the reader.

| Reader | Model alias | Local chat completions URL |
|---|---|---|
| Inkling 2 Mini | `inkling` | `http://127.0.0.1:18357/v1/chat/completions` |
| Muse Glimmer 1.5 | `muse` | `http://127.0.0.1:18358/v1/chat/completions` |

For a remote server, set `SLIDE_MATCH_URL` to its full HTTPS chat completions URL and `SLIDE_MATCH_MODEL` to its exact model ID. Supply `SLIDE_MATCH_TOKEN` through your secret store if required. Set `SLIDE_MATCH_PROTOCOL=vllm` only for a compatible endpoint. Clear or change overrides before switching profiles. Only send authorized documents. The reader sends questions and page views to the configured model.

```sh
slide-match --reader inkling read examples/ForestFlat.pdf \
  'In ForestFlat.pptx slide 2, match the trees to their location' --html inkling-live.html
slide-match --reader glimmer read examples/Workshop.pdf \
  'Match the trees to their location.' --html glimmer-live.html
```

PDF and image inputs work directly. When your local converter image differs, export the presentation to PDF first and use PDF page numbers. Native PPTX conversion expects a local rootless Podman converter named `localhost/slide-pilot:visual-v1`. Automatic visual selection searches up to 36 visible pages. Specify a page for longer decks and near-identical revisions. Save each result to a fresh filename. HTML and JSON outputs can contain document content.

### Model-controlled tools

Point your MCP client at the absolute path to `slide-match` inside the installed environment. Use an allowlist of local files. For example, a client can start this process over stdio.

```sh
slide-match --reader inkling mcp /absolute/path/to/approved.pdf
```

The four templates under `opencode/` show the two supported configuration layouts. Pick one for your client and reader, replace the paths and supply your approved host settings to the client. The model can call `find_diagram`, `diagram_matches`, `review_diagram`, `inspect_match` and `trace_regions`. It can inspect the raw pixels along a route or change a proposed subject boundary and trace again. Exploratory changes do not overwrite the original answer. The default setup disables model-supplied Python.

## 4. Verify and roll back

Verify the path from Pine to Nevada in the Inkling example, and Pine to Mesa plus an incomplete Larch route in Glimmer. Try an actual deck with an unconnected item before sharing the companion. Spurious links are possible, especially where captions sit away from the pictures. The examples are recorded demonstrations.

To revert the chat change, disable the companion and select the original Pipe. To revert the CLI or MCP change, restore the previous executable path or deactivate the standalone environment. Switch back to your previous WebUI image if you installed the reader there. The original data and scripts need no restoration.

## Source and notices

The readable package source is in `source/`. To build a wheel in a separate development environment, install setuptools 72 or newer and wheel 0.44 or newer, then run `python source/match_reader/distribution/build.py rebuilt`. The build checks the seven small CPU models and their supporting files. The notices, alphabet and Apache 2.0 text for the PaddlePaddle detector and English recognizer are in `source/match_reader/weights/`. The vision-language model weights and inference service are supplied separately.
