# Rebuilding and testing the panel edition

For an existing folder library, [upgrade in place or run the small builder in your RC8 checkout](../README.md). Both build commands below produce the Python and JSON versions of the same Function. The published build archive contains build.py as __main__.py alongside base43.py, hooks.txt and support.txt.

The base file is the code-only folder Pipe generated with the default library ID by [Slide Pilot 4.3](https://github.com/andrewwer416/slide-pilot/tree/941888c3cb72d200e49c23fb6319d3251f7dd1de). It contains no snapshot, addresses or credentials. Build from the reviewed [RC8 source](https://github.com/andrewwer416/slide-pilot/tree/08f0cd4ae48f34a82c04b38963967420648d89f2).

From the root of this branch, with a separate RC8 source checkout at `../rc8`, run the following. The build uses Python's standard library. The tests use the image libraries and Pydantic 2 from a compatible test environment.

```sh
python3 -I maintenance/build.py maintenance/base43.py ../rc8/source/match_reader rebuilt
python3 -I maintenance/verify.py rebuilt/slide_pilot_vision_match.json ../rc8/examples
python3 -I maintenance/verify.py rebuilt/slide_pilot_vision_match.json ../rc8/examples --protocol vllm
```

The published Function was generated using Python 3.10. Python's code formatting and zlib compression can differ between versions. The builder checks the binary model manifest, rewrites internal module imports as static function calls, and inserts the reader at two control points in High mode. It removes the standalone network client. The reader receives only the slide candidates already selected by the Pipe and sends requests to the same authenticated WebUI callback. It uses the application's existing PDF renderer.

The test creates temporary folder libraries from the two public PDFs. Access denial, model registration, mismatched folder identity and renderer settings are checked before visual queries. The default test requires identical model requests including the PNG crops. In the other protocol modes it compares the images and verifies the payload format against the recorded observations. The WebUI model gateway is simulated. No current model weights for Inkling or Glimmer are needed.

## When the server limits upload size

The default JSON carries the weights and is the only file needed on a compatible existing installation. If the upload limit rejects that file and the operator has access to the original private library folder, the builder can also create a smaller Function with `--compact`. It has the same Function ID. Place the seven `.onnx` files and `english.txt` from `../rc8/source/match_reader/weights/` at the top level of the backend's private library directory with `match-rc8-` prepended to each filename. Do not replace the existing index or any PDF. The Function checks each asset's byte count and digest before using it. Only data files can be read this way. Use the self-contained JSON for a library published with the original volume copy helper, which copies only the PDF files and index.

```sh
python3 -I maintenance/build.py maintenance/base43.py ../rc8/source/match_reader rebuilt --compact
python3 -I maintenance/verify.py rebuilt/slide_pilot_vision_match_compact.json ../rc8/examples --assets ../rc8/source/match_reader/weights
```
