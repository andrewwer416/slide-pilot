# Folder diagram reader

Follow the [in-place upgrade](../README.md#upgrade-an-existing-folder-pipe). The normal `package.sh --folder` export builds this reader into the chat Function under your existing ID. The folder index and source PDFs keep their existing format.

## How it works

High effort with Auto evidence routes diagram assignments, photo matching, individual connections and direct-link questions through the reader. It checks the permitted slide scope, measures paths locally, asks the registered model to read selected views and crops, and formats the measured results directly. A failed read never triggers a free-form guess. Low, Medium, Standard, Strict, explicit searches, ordinary questions, multi-slide comparisons and the separate Data Function workflow retain their previous routes.

The reader chooses one slide before it inspects paths or matches subjects. A filename and slide number go directly to that slide. Otherwise the reader uses the ranked search results and compares small previews in groups of up to six. When search has no scores, a scope of up to 36 slides can use visual selection alone. Setting document tools to Off keeps the search shortlist. If the model finds no match or the previews look like competing revisions, the reader asks for a slide number.

The folder reader opens one PDF at a time. It verifies each needed file in 1 MiB chunks once per unchanged revision within the question. PDFium can revisit the selected page directly on disk for crops, labels and vector paths. File size can affect verification time. There is no combined PDF size limit. The effort summary reports how many candidate slides were considered and how many were analyzed. A measured path can still be wrong, especially at an occlusion or junction.

## Checks and troubleshooting

- **Check reader** verifies the library index, registered vision model, local rendering and all seven CPU model loaders. It sends no inference request. It requires Python 3.10+, Pydantic 2, Pillow with scalable fonts, NumPy, OpenCV, PDFium and ONNX Runtime with CPU support.
- **Check reader live** is a separate administrator command. It checks the same prerequisites and sends a generated blue square to the configured High model using the authenticated WebUI gateway. It verifies a structured color answer. A pass confirms that request, without measuring accuracy on your diagrams.
- **Check library** checks the referenced PDFs. If the live test passes but a slide fails, try its exact name and slide number. An error now distinguishes selection, PDF preparation, model calls, unfinished replies and local analysis. Save the short error, with private names omitted.
- **Check vision settings** shows the requested diagram budget and saved model limits. For HTTP 401 or 403 check the registered model connection and account permissions.

### Completion limits

Leave `VISION_MAX_TOKENS=0` for automatic diagram limits. Match starts vLLM and JSON mode at 2,048 completion tokens, including reasoning. With llama.cpp the initial limit depends on the observation grammar. If a response ends with `finish_reason=length`, Match discards the entire response and retries just that observation with up to 8,192 tokens. It keeps the larger allowance for the remaining observations in that question. A second cutoff ends the read. A positive `VISION_MAX_TOKENS` caps both requests, so a low saved value can leave no room for a retry. The next question starts fresh.

On vLLM, Match requests `reasoning_effort=low` for [Glimmer 1.5](https://dev.meta.ai/docs/muse-glimmer/settings) and `minimal` for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). The ordinary High setting is independent. If a custom model ID shows the wrong profile in **Check reader**, correct `MATCH_READER`. For a persistent limit error, compare the requested and reported counts, when available. Check saved model settings and the server's context length. Glimmer 1.5 needs room for reasoning even on short questions. Its vLLM reasoning parser is `muse`.

The model profile and server format are independent. Use `vllm` for vLLM structured outputs, `llama` for llama.cpp grammar, and `openai` for JSON object mode. The default `auto` starts with vLLM. A format-specific HTTP 400 or 422 can switch the current read once to JSON mode. It keeps the same model, user and permitted images. Explicit protocols stay fixed. The adapter does not retry authentication failures, timeouts or throttling. Existing saved Valve values take precedence over defaults.

## Source and maintenance

The reader is based on [the published RC8 source](https://github.com/andrewwer416/slide-pilot/tree/08f0cd4ae48f34a82c04b38963967420648d89f2/source/match_reader) and its [admin-panel adapter](https://github.com/andrewwer416/slide-pilot/tree/6cedac4fe277b940308016f5c55fdad86252fd46/maintenance). This checkout includes the required Python modules and data. Packaging never downloads them. The WebUI transport replaces the standalone HTTP client. The generated Function imports no Python code from a slide folder, model output or repository checkout. Its embedded model data is verified against [these hashes](models.json). The [model notices](weights/NOTICE.txt) and [Apache license](weights/Apache-2.0.txt) accompany the data and are included in the generated source.

`build.py` follows static imports from the reader entry points and rewrites internal imports as calls to lazy module factories. `runtime.txt` provides the host bindings in the exported Pipe. The model inventory is checked before publishing a new index. A code-only build leaves an existing library untouched. The shipping command mounts this directory read-only into the installed packaging image.

Run `python -m unittest discover -s tests -p 'test_*match*.py'` in a checkout with the project dependencies. The tests use a simulated gateway, a generated index and temporary PDFs with sparse streams to exercise oversized sources. The [published examples](https://github.com/andrewwer416/slide-pilot/tree/08f0cd4ae48f34a82c04b38963967420648d89f2/examples) are independent of the installation.
