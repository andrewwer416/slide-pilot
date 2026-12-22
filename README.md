# Slide Pilot Match RC8 for the Open WebUI Admin Panel

Use your existing Slide Pilot **folder library**, Docker image and registered vision model. You can upgrade in place. The Python file and JSON contain identical Function code, including seven small CPU models. Pick one method. Each file is about 28 MiB. Neither method runs an installer.

## Upgrade your current Pipe in place

1. In **Admin Panel → Functions**, export a private backup of your existing Slide Pilot chat Pipe. Save its Valve values separately, since an export can omit them.
2. [Save the Python file](https://raw.githubusercontent.com/andrewwer416/slide-pilot/webui-match/slide_pilot_vision_match.py). Open it as plain text and copy the entire contents. You do not need to run it.
3. Choose **Edit** on that same chat Pipe. Replace the code with the copied Python, leave the name and ID unchanged, then save. This changes the Function for everyone who already has access.
4. Review the existing **Valves**. Confirm `ALLOWED_USERS`, `LIBRARY_DIR` and your model IDs. Set `LIBRARY_ID` to the ID used in the original folder packaging command if it differs from `slide_pilot_vision`. For vLLM structured outputs select `vllm` in `MATCH_PROTOCOL`.
5. Start a new chat with that same Pipe as an allowed administrator. Send **Check reader**, then **Check library**. Use **High** effort and **Auto** evidence for a diagram question. The checks make no live vision requests.

Keep using the edited Pipe. If you need to roll back, restore your saved Python and check the original Valves. If you customized the Python inside the old Pipe, replacing its code replaces those edits as well.

## Rebuild the Python upgrade from your RC8 checkout

The [published Python file](https://raw.githubusercontent.com/andrewwer416/slide-pilot/webui-match/slide_pilot_vision_match.py) is ready to paste. If you prefer to build it yourself, run these commands from the machine with your existing RC8 checkout. No WebUI shell, container rebuild, package installation or deck export is needed.

```sh
cd ~/slide-pilot-match-rc8
curl -fLO https://raw.githubusercontent.com/andrewwer416/slide-pilot/webui-match/build-webui.zip
python3 -I build-webui.zip
```

Python runs the ZIP directly. Use Python 3.10 or later. This directory must contain `source/match_reader`. The builder reads the local RC8 source and weights and writes the two generated files into `rebuilt/`. Repeating the build replaces those outputs. Use **`rebuilt/slide_pilot_vision_match.py`** for an existing Pipe. Paste the complete file into the code editor as described above.

The [small build archive](https://raw.githubusercontent.com/andrewwer416/slide-pilot/webui-match/build-webui.zip) contains four inspectable source files from [maintenance](maintenance/). For an offline build, download it elsewhere and transfer it to the RC8 directory. The build itself needs no network. The release was made with Python 3.10. Other Python or compression library versions may produce different file hashes.

## Optional separate test Pipe

[Download the JSON](https://raw.githubusercontent.com/andrewwer416/slide-pilot/webui-match/slide_pilot_vision_match.json) only if you want to switch between the old and new versions during testing. Save it as `slide_pilot_vision_match.json`.

1. In **Admin Panel → Functions**, choose **Import** and select the JSON. It creates **Slide Pilot Vision · Match RC8** under the new ID `slide_pilot_vision_match`. Keep it private and review the Function before activation.
2. Open the new Function's **Valves**. Copy `ALLOWED_USERS`, `LIBRARY_DIR` and `VISION_MODEL` from your working Pipe. Include the administrator account that will test it. Copy `HIGH_VISION_MODEL`, `EMBED_MODEL` and `RERANK_MODEL` if you use them. Restrict access to the same audience as your library.
3. Leave `LIBRARY_ID` at `slide_pilot_vision` unless your original `package.sh --id` was different. Use the **original ID**. The new Function points to the same folder. Keep `RENDER_URL` empty, evidence on **Auto** and effort on **High**.
4. If your vision server uses vLLM structured outputs, choose `vllm` under `MATCH_PROTOCOL`. The default `llama` uses llama.cpp grammar. For an endpoint supporting JSON mode choose `openai`. The server software determines this setting. The model's quantization alone cannot tell you which format it accepts. `MATCH_READER` recognizes Muse or Glimmer in the selected model ID and otherwise uses Inkling. For a custom alias choose the profile explicitly.
5. Save, enable the new Pipe and start a chat with it. Send **Check reader** as an allowed administrator. A ready result means the library index, model registration, renderer and local CPU model loaders passed. It makes no call to your vision model. Then ask one real question, such as **High: In MyDeck.pptx slide 3, match the trees to their locations**. Replace the filename and slide number. The effort summary on a measured answer displays **Slide Pilot Match RC8**, the slide count and the number of visual observations.

## Keep updating slides as usual

Use the same `package.sh` and `webui_library.py` commands from your existing Slide Pilot folder when you change your decks. Keep the same folder mode, ID and embedding settings. Repeat your existing copy step if your installation uses a volume copy. The index and PDFs are read from that existing location. The original packager still generates its own chat JSON. Leave the Match Function installed when refreshing only the library. You do not need to run `upgrade.sh`, use a separate clone, regenerate a companion or install the standalone wheel.

If you chose a separate Pipe, disable it and select the original Pipe to roll back. This does not change the library. The separate CLI, MCP and wheel setup is for users who want those interfaces.

## What is checked

The administrator-provided JSON contains the measure-and-review reader in ordinary Python. Only model data is base64 encoded in the added reader. It never imports executable files from the slide library or edits the server's Python environment. The existing WebUI gateway receives the question and views of eligible pages under the requesting user's identity. Existing library access controls apply before reading any slide. Every approved user can query all documents in that library.

The host must already support Python 3.10 or later, Pydantic 2, Pillow with scalable fonts, NumPy, OpenCV, ONNX Runtime with CPU support and PDFium. **Check reader** reports unavailable components. A ready result cannot establish how a live gateway forwards model-specific parameters. **Check library** checks the existing PDF mount. A remote renderer or a separate Data Function is outside the scope of this folder edition.

The two packaged examples were verified with saved model observations and a simulated WebUI gateway. Review ambiguous diagrams against the original slide, especially where pictures, labels and lines overlap. The verification does not establish 95% accuracy on new presentations.

## Source and notices

The original folder Pipe comes from [Slide Pilot 4.3](https://github.com/andrewwer416/slide-pilot/tree/941888c3cb72d200e49c23fb6319d3251f7dd1de). The [RC8 source and example PDFs](https://github.com/andrewwer416/slide-pilot/tree/08f0cd4ae48f34a82c04b38963967420648d89f2) are public. The [maintainer files](maintenance/) document how the Function is built and tested. The PaddlePaddle notices and Apache 2.0 text are included with the JSON and in [notices](notices/). The release contains no customer library, saved access list or server credentials.
