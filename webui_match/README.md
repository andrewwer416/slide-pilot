# Folder diagram reader · Match RC9

Follow the [in-place upgrade](../README.md#upgrade-an-existing-folder-pipe). The normal `package.sh --folder` export builds this reader into the chat Function under your existing ID. The folder index and source PDFs keep their existing format.

## How it works

High effort with Auto evidence routes diagram assignments, photo matching, individual connections and direct-link questions through the reader. It checks the permitted slide scope, measures paths locally, asks the registered model to read selected views and crops, and formats the measured results directly. A failed read never triggers a free-form guess. Low, Medium, Standard, Strict, explicit searches, ordinary questions, multi-slide comparisons and the separate Data Function workflow retain their previous routes.

The reader chooses one slide before it inspects paths or matches subjects. A filename and slide number go directly to that slide. Otherwise the reader uses the ranked search results and compares small previews in groups of up to six. When search has no scores, a scope of up to 36 slides can use visual selection alone. Setting document tools to Off keeps the search shortlist. If the model finds no match or the previews look like competing revisions, the reader asks for a slide number.

The folder reader opens one PDF at a time. It verifies each needed file in 1 MiB chunks once per unchanged revision within the question. PDFium can revisit the selected page directly on disk for crops, labels and vector paths. File size can affect verification time. There is no combined PDF size limit. The effort summary reports how many candidate slides were considered and how many were analyzed. A measured path can still be wrong, especially at an occlusion or junction.

### Small captions and thin connectors

The reader checks the model's list of names against the printed slide before matching. It can widen a clipped crop to read the remaining letters, use PDF glyph positions to separate adjacent names and check whether two captions have distinct contact points. A longer name needs support in the local text. A single multiword name can stay together even when the overview splits it.

When captions crowd the next row of pictures, the reader looks for the same caption placement across several visible frames. A picture with no readable caption can stay unnamed. On editable diagrams, separate strokes can end at the same named box.

When the first pass misses a route, the reader can render the selected page at twice the normal resolution. It traces edges at that resolution and separately checks for a narrow change in color or brightness with background on both sides. The traces must agree on the route and the two contacts. The reader also checks for breaks, ambiguous turns and lines that continue past the labels. This runs locally with the existing CPU dependencies. There is no extra vision request for edge detection and no new setting.

The effort summary shows how many pairs this check recovered when it contributed to the answer. “No complete route” means the reader could not verify a continuous path. A very faint line can disappear entirely from a compressed screenshot. An export that preserves the original PowerPoint line shapes gives the reader more evidence.

## Checks and troubleshooting

- **Check reader** verifies the library index, registered vision model, local rendering and all seven CPU model loaders. It sends no inference request. It requires Python 3.10+, Pydantic 2, Pillow with scalable fonts, NumPy, OpenCV, PDFium and ONNX Runtime with CPU support.
- **Check reader live** is a separate administrator command. It checks the same prerequisites and sends a generated blue square to the configured High model using the authenticated WebUI gateway. It verifies a structured color answer. A pass confirms that request, without measuring accuracy on your diagrams.
- **Check library** checks the referenced PDFs. If the live test passes but a slide fails, try its exact name and slide number. An error now distinguishes selection, PDF preparation, model calls, unfinished replies and local analysis. Save the short error, with private names omitted.
- **Check vision settings** shows the requested diagram budget and saved model limits. For HTTP 401 or 403 check the registered model connection and account permissions.

The model profile and server format are independent. Use `vllm` for vLLM structured outputs, `llama` for llama.cpp grammar, and `openai` for JSON object mode. The default `auto` starts with vLLM. A format-specific HTTP 400 or 422 can switch the current read once to JSON mode. It keeps the same model, user and permitted images. Explicit protocols stay fixed. The adapter does not retry authentication failures, timeouts or throttling. Existing saved Valve values take precedence over defaults.

### Reasoning and completion limits

The administrator's **Valves** control every High observation. The chat's effort selector still chooses Low, Medium or High. The model profile controls the reader and the server format controls the request syntax. Neither changes the requested effort or token limit.

- `HIGH_REASONING_EFFORT` defaults to `xhigh`. [Glimmer 1.5](https://dev.meta.ai/docs/muse-glimmer/settings) supports `low`, `medium`, `high` and `xhigh`. [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) also accepts `minimal`. Choose `Open WebUI` to omit the effort field. A rejected effort produces a diagnostic. The reader never silently lowers it.
- `VISION_MAX_TOKENS` sets `max_tokens` directly. A new folder Pipe requests `32768` tokens, including reasoning. A saved `0` keeps the Open WebUI or server default and disables the optional budget retry. The Function leaves sampling temperature and seed to the deployment.
- `MATCH_INITIAL_TOKENS` defaults to `0`, so the first request uses the full limit. To try a lower first limit, set it to a positive number below `VISION_MAX_TOKENS`. For example, with `8192` and a maximum of `32768`, Match starts at 8,192. On `finish_reason=length` it discards the incomplete response, repeats only the interrupted observation at 32,768 and keeps that budget for the rest of the question. It never retries a second cutoff or uses partial replies as evidence.
- `HIGH_TIMEOUT_SECONDS` sets the overall High reading deadline. Increasing the token ceiling can increase time spent on each call. The provider or proxy may enforce a shorter timeout.

Save the valves, then send **Check reader live**. Look for **Vision test passed** and the requested values. The expanded answer details show the settings requested for that question, including a retry if one happened. **Check reader** and **Check vision settings** can flag a saved Open WebUI `max_completion_tokens` value that may replace the requested `max_tokens`. The Function cannot verify the final server configuration. If a custom model ID selects the wrong profile, correct `MATCH_READER`.

## Source and maintenance

The reader is based on [the published RC8 source](https://github.com/andrewwer416/slide-pilot/tree/08f0cd4ae48f34a82c04b38963967420648d89f2/source/match_reader) and its [admin-panel adapter](https://github.com/andrewwer416/slide-pilot/tree/6cedac4fe277b940308016f5c55fdad86252fd46/maintenance). This checkout includes the required Python modules and data. Packaging never downloads them. The WebUI transport replaces the standalone HTTP client. The generated Function imports no Python code from a slide folder, model output or repository checkout. Its embedded model data is verified against [these hashes](models.json). The [model notices](weights/NOTICE.txt) and [Apache license](weights/Apache-2.0.txt) accompany the data and are included in the generated source.

`build.py` follows static imports from the reader entry points and rewrites internal imports as calls to lazy module factories. `runtime.txt` provides the host bindings in the exported Pipe. The model inventory is checked before publishing a new index. A code-only build leaves an existing library untouched. The shipping command mounts this directory read-only into the installed packaging image.

Run `python -m unittest discover -s tests -p 'test_*match*.py'` in a checkout with the project dependencies. The tests use a simulated gateway, a generated index and temporary PDFs with sparse streams to exercise oversized sources. They also cover clipped and merged captions, ambiguous intersections, broken and faint strokes, and the final answer table in the packaged Function. The [published examples](https://github.com/andrewwer416/slide-pilot/tree/08f0cd4ae48f34a82c04b38963967420648d89f2/examples) are independent of the installation.
