# Folder diagram reader

Follow the [in-place upgrade](../README.md#upgrade-an-existing-folder-pipe). The normal `package.sh --folder` export builds this reader into the chat Function under your existing ID. The folder index and source PDFs keep their existing format.

## How it works

High effort with Auto evidence routes diagram assignments, photo matching, individual connections and direct-link questions through the reader. It checks the permitted slide scope, measures paths locally, asks the registered model to read selected views and crops, and formats the measured results directly. A failed read never triggers a free-form guess. Low, Medium, Standard, Strict, explicit searches, ordinary questions, multi-slide comparisons and the separate Data Function workflow retain their previous routes.

A pinned question reads the named slide. Without a pin, the reader can compare contact sheets for up to 36 slides in scope. Larger libraries use the retrieval shortlist. Document tools set to Off also use the shortlist. Choose a deck and slide number to bypass shortlisting when nearby slides look alike or the label is missing from search. The selected source PDFs must fit within a combined 256 MiB. A library can be much larger. A measured path can still be wrong, especially at an occlusion or junction.

## Checks and troubleshooting

- **Check reader** verifies the library index, registered vision model, local rendering and all seven CPU model loaders. It sends no inference request. It requires Python 3.10+, Pydantic 2, Pillow with scalable fonts, NumPy, OpenCV, PDFium and ONNX Runtime with CPU support.
- **Check reader live** is a separate administrator command. It checks the same prerequisites and sends a generated blue square to the configured High model using the authenticated WebUI gateway. It verifies a structured color answer. A pass confirms that request, without measuring accuracy on your diagrams.
- **Check library** checks the referenced PDFs. If the live test passes but a slide fails, try its exact name and slide number. An error now distinguishes selection, PDF preparation, model calls, unfinished replies and local analysis. Save the short error, with private names omitted.
- **Check vision settings** shows the existing model limits. For a length failure check the model's completion limit and server reasoning settings. For HTTP 401 or 403 check the registered model connection and account permissions.

The model profile and server format are independent. Use `vllm` for vLLM structured outputs, `llama` for llama.cpp grammar, and `openai` for JSON object mode. The default `auto` starts with vLLM. A format-specific HTTP 400 or 422 can switch the current read once to JSON mode. It keeps the same model, user and permitted images. Explicit protocols stay fixed. The adapter does not retry authentication failures, timeouts or throttling. Existing saved Valve values take precedence over defaults.

## Source and maintenance

The reader is based on [the published RC8 source](https://github.com/andrewwer416/slide-pilot/tree/08f0cd4ae48f34a82c04b38963967420648d89f2/source/match_reader) and its [admin-panel adapter](https://github.com/andrewwer416/slide-pilot/tree/6cedac4fe277b940308016f5c55fdad86252fd46/maintenance). This checkout includes the required Python modules and data. Packaging never downloads them. The WebUI transport replaces the standalone HTTP client. The generated Function imports no Python code from a slide folder, model output or repository checkout. Its embedded model data is verified against [these hashes](models.json). The [model notices](weights/NOTICE.txt) and [Apache license](weights/Apache-2.0.txt) accompany the data and are included in the generated source.

`build.py` follows static imports from the reader entry points and rewrites internal imports as calls to lazy module factories. `runtime.txt` provides the host bindings in the exported Pipe. The model inventory is checked before publishing a new index. A code-only build leaves an existing library untouched. The shipping command mounts this directory read-only into the installed packaging image.

Run `python -m unittest discover -s tests -p 'test_folder_match.py'` in a checkout with the project dependencies. The tests use a simulated gateway and a generated index. The [published examples](https://github.com/andrewwer416/slide-pilot/tree/08f0cd4ae48f34a82c04b38963967420648d89f2/examples) are independent of the installation.
