# Slide Pilot 4.3.0rc3 · Start with Auto

Ask a question in plain language. The importer examines the presentation once. The reader chooses what to inspect and when to zoom. **Leave Diagram evidence at Auto, Document tools at Auto and Effort at High.** No tool installation, MCP service or extra model is needed for the new measurements.

## See the difference

Open **Walkthrough.html** in the extracted release. It works offline. On slide 7 at 1,000 pixels, switch between Before and New default. Follow the blue line through eight bends from the forklift to the excavator. Select another line or zoom into either photo. Try slide 10 at 1,600 pixels to see a missed dashed line. The walkthrough uses saved measurements and separately reports chat outcomes.

## Try the packaged reader

The demo contains 39 visible slides from four synthetic files. It uses keyword and diagram search so you can try it with your existing vision model. Install only one of the two formats. The demo uses its own ID, `slide_pilot_automatic`. Both imports start disabled and the empty access list denies everyone.

1. In Open WebUI, open **Admin Panel → Functions**. Import `demo/split/slide_pilot_automatic_data.json` and leave it disabled and non-global. Then import `demo/split/slide_pilot_automatic.json`.
2. On the **Slide Pilot · Auto** Pipe, set `ALLOWED_USERS` to the intended account IDs or trusted emails and `VISION_MODEL` to the exact registered ID of the existing vision model. Include your administrator account to use the checks. Set the model’s WebUI access to Private and restrict it to the intended accounts. Enable only the Pipe. Keep it non-global.
3. Select **Slide Pilot · Auto** in a new chat. As an approved administrator, send `Check renderer` and `Check library`. With local PDFium, expect a successful renderer check and 38/38 eligible pages reviewed, 0 degraded and 1 simple native page skipped. If local rendering is unavailable, the split format also supports the separate authenticated renderer described in `source/README.md`.
4. Try the questions below. A user can ask them without selecting a tool. The standard library commands work without model access.

| Ask | What to look for |
|---|---|
| In Harbor.pptx slide 1, where does Intake point? | Intake → Seal check, with a connector ID and revision. A verified native connection needs no model call. |
| In Pixels1000.pdf slide 7, which photo is connected to Lift #17 by the line? Give the caption at the other end. | The correct caption is “pit 2”. This is a live visual read. The answer can vary by model. |
| In Pixels1000.pdf slide 7, is Lift #17 connected to Span-7? | The line ends at pit 2. Span-7 belongs to another pair. |
| In Harbor.pptx slide 3, which bay is for refrigerated loads after 11:30? | Bay 9 for Wednesday refrigerated loads. The exception overrides the table. |

To inspect the stored measurements without a model, use `Trace: Pixels1000.pdf slide 7`. Four candidate paths should appear. The letters A and B identify endpoints. They carry no directional meaning.

**Folder alternative.** If the split upload is too large, make `demo/folder/slide_pilot_automatic_library/` readable inside the backend and import only `demo/folder/slide_pilot_automatic.json`. Set the two account and model fields above and the absolute backend `LIBRARY_DIR`. Leave `RENDER_URL` blank. Folder libraries require local PDFium. Keep the library private. Both formats expose every included deck to everyone you allow.

## Upgrade your own library

Back up the current Pipe code, private settings, Data Function or mounted folder and packaging directory. Use the new source on the preparation host. Keep your private certificates and configuration out of the release. Put the approved original PPTX and PDF files in `decks/`. Use the same library ID and storage mode as before.

For a folder installation named `slide_pilot_vision`, run the following from the extracted release.

```sh
cd source
# For Podman hosts set ENGINE=podman in the environment.
unset SLIDE_PILOT_IMAGE
sh pilot.sh build
sh package.sh --folder --id slide_pilot_vision --name "Slide Pilot Vision"
```

For a two-Function install omit `--folder`. If you already use hybrid search, keep `--hybrid` and the original embedding settings. The demo needs no embedding service. Hybrid indexing can send text and images to the configured provider. Only use providers approved for the documents.

The new packaging image uses `localhost/slide-pilot:visual-v1`. Build it once. Check the final **Visual indexing v2** line before publishing. A degraded page may lack caption or endpoint analysis. Correct missing local OCR dependencies or rebuild with the new image and run the same import again. Completed pages are cached. Native text, ordinary tables and charts can skip the expensive review.

- For a folder, publish the new `data/packages/<id>_library/` and replace the Pipe code with the generated `<id>.py`. The included `upgrade/slide_pilot_vision-4.3.0rc3.py` applies only to that exact folder ID.
- For a split library, replace the disabled Data Function and the matching Pipe together. Leave Data disabled and non-global. Verify the allowlist before enabling the Pipe.
- A code-only update can read earlier PDF libraries. Reimport the originals to get the new measurements. On an earlier library the coverage check reports unavailable.
- Run the renderer and library checks, then try a known connection, a deliberately wrong connection and an ordinary lookup. To roll back, restore the previous Pipe, settings and library together. The previous image tag remains available if installed.

## One diagram setting

| Diagram evidence | Behavior |
|---|---|
| **Auto** · default | High checks literal attachments and offers general zoom, text, subject, path and stroke tools. A measured photo layout or a verified PowerPoint attachment unlocks label zoom, connected close-ups and available evidence details. Broader planning and verification require supporting measurements. A generated visual answer can still be wrong. |
| **Strict** | For detected connection questions, only a supported direct PowerPoint attachment can produce a connection answer. Otherwise it withholds the link. This can miss correct links in photos, PDFs and complex drawings. It relies on English question detection. |
| **Standard** | High keeps general text and region inspection. It skips the specialist page tools, automatic connector check and direct attachment answer. Stored evidence can still influence search. |

The only per-user choice is **Effort**. The administrator form has 14 fields for folder libraries and 15 for split libraries, including access, model and renderer settings. Most installations can keep the defaults after configuring access and models. No separate switch is needed for OCR, endpoint ownership, stroke recovery, caption zoom or original object inspection.

Existing saves migrate on load. Explicit `EVIDENCE_MODE` wins. Older evidence-only settings map to Strict. Otherwise a disabled High connector check maps to Standard. The older extra-tools flag is superseded. A saved retry limit of zero still disables follow-up reads. Check the selected mode on the first save and use `Check vision settings` to review saved limits.

## Verify the release offline

With Python 3.11 and the packages in `requirements.txt`, run these checks in the extracted release directory. The demo check exercises the exported Auto reader in both storage modes, then tests Strict. The stress runner evaluates Strict separately. Neither needs a live server.

```sh
sha256sum -c SHA256SUMS
python3 check_demo.py .
python3 stress/check_stress.py
python3 source/field_benchmark.py --library demo/split/slide_pilot_automatic_data.json
```

The editable sources and two flattened copies are in `demo/decks/`. See `RESULTS.md` for grading, the independent comparison and remaining failure modes. The bundled test assets are synthetic. No private decks, model weights or credentials are included.
