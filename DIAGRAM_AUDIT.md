# Slide Pilot 4.0.0 diagram audit

## Where the old system lost the answer

Three separate errors can produce the same wrong match. Start with the one you can measure earliest.

| Observation | Evidence from the audit | Change |
|---|---|---|
| The correct page never reaches the reader | At 1,600 pixels, 3.4.2 found all 24 unique assembly codes first, yet indexed just 32 of 108 endpoint names exactly. Borders and connectors confused OCR. | Where the native text is sparse, retry OCR inside missed cards with their borders and surrounding lines masked. Store the word rectangles. |
| A similar page wins | Queries requiring two labels often retrieved pages with just one. Whole-page similarity and text reranking can favor these pages. | Preserve explicit label pairs and station identifiers during retrieval and after reranking. The search report identifies both-label matches. A pair of names on one slide is only a retrieval clue. |
| The page is right but the endpoint is wrong | Two test slides use the same four labels in the same positions. Only the crossing changes. A proximity rule made 39 false links in 24 diagrams. A confident first read could also stop all zooms. | Measure visible paths before asking the reader to check the two endpoints together. Show the entire route in the same request. Keep conflicting structured answers unresolved. |

I used revision `d185819` (3.4.2) as the baseline. There were no private slides in `decks/`. A local Nemotron embedding instance was available for the retrieval experiment below. The Inkling endpoint was unavailable and I found no local Inkling or Nemotron 1B reranker weights. Reader tests used simulated replies. I did not add a Docling dependency, deploy to WebUI or change private library settings.

## What changed in 4.0

Slide Pilot now builds a **connection index** alongside text, OCR and optional embeddings. Each record describes the selected PDF page, visible nodes and caption bounds, the measured route, its extraction method and any candidate arrowhead. The index is cached per source, page, OCR settings and geometry version. The first build does extra local work. Later builds can reuse unchanged pages independently of the embedding cache.

- `Links: S-233` returns named paths touching a station. `Links: Saffron | Juniper` asks for both endpoints. This searches all permitted slides in the selected library, showing up to 50 results. It skips rendering and model calls. A missing result can mean missing text, an unindexed page or ambiguous geometry.
- `Trace: routing.pptx slide 2` includes unnamed endpoints and coordinates on a specific slide. It uses indexed measurements when available. Older PDF packages can still be traced on demand. The HTTPS renderer supplies pixels for a fresh trace if configured.
- `Search: Which slides have a connector between Alder and River?` favors a measured pair over pages that merely contain the two words. The preference survives reranking. It applies to explicit connection questions, including undirected existence checks. Verify direction separately. Questions about both labels without a relationship still retrieve their co-occurrence.
- High reuses the measurements and renders a verification sheet directly from the selected slide. If a final Item/Finding table assigns an exact known label to the wrong known neighbor despite a unique named path, High flags the conflict as unresolved. This last check works even when both model replies repeat the same error. It does not adjudicate free-form prose, synonyms or unmeasured routes.

Use **the original editable slide** when possible. A common failure in this test came from the way a cropped picture was stored. The hidden image extended well past the edges displayed in PowerPoint. A detector reading the image transform alone missed every native route on the first trial. The new detector intersects the transform with the visible clip rectangle before testing landings.

## Difficult photo diagrams

[Open the hardest slide](docs/field-hardest.png) · [Inspect a sheet of measured paths](docs/field-trace.png) · [Photo source and generation prompt](docs/field-asset.md)

The Field deck has 12 editable slides with nine photographs per slide. Every slide has a five-stop gradient. The cases use competing captions above, below, sideways and at angles, missing labels, unrelated notes, multiple fonts, overlapping strokes, shared segments, hairlines on a dark gradient, interrupted runs, a covered path and dashed lines. Arrowless connectors consist of independent line objects in shuffled order with some pieces drawn backwards. Two near-identical slides change the destinations. The same artwork is also supplied as two flattened PDFs. This is a regression set created during the work.

| Input | Correct geometry | Extra paths | Unsupported matches withheld | Entire graphs correct | Correct path and both captions |
|---|---:|---:|---:|---:|---:|
| Editable Field.pptx exported by the packager | 42/43 | 0 | 17/17 | 11/12 | 34/35 |
| Flattened at 1,600 px | 30/43 | 0 | 17/17 | 5/12 | 16/35 |
| Flattened at 1,000 px | 25/43 | 0 | 17/17 | 4/12 | 8/35 |

The last column is the strict automatic matching test. Thirty-five of the 43 links have captions printed at both ends. A missing link, a blank caption or an incorrect transcription fails the pair. The geometry scorer identifies each photographed subject from its location **after** tracing and requires a unique landing within 14 design pixels of the original photograph boundary on a 1,600 × 900 slide. No subject names or source rectangles enter the detector. The measured geometry score does not imply that a model recognized the photographed object.

On slide 12 the native check missed the drone–dome path where the line meets the highlighted caption. For the two flattened copies, a common error was losing strokes near words and bends. The detector uses opposing local contrast samples on gradients, rectangle edges plus interior texture for photos, and agreement between multiple thresholds on small photo pages. It also retries OCR with photographs masked and local contrast enhanced. In a comparison with the same native-pixel geometry and the original OCR, the number of exact visible captions among recovered endpoints at 1,600 pixels rose from 29/55 to 43/55. At 1,000 pixels 30/46 were exact in the final run. Image-only inputs still need visual review.

## Live Nemotron retrieval

I ran the locally available **Nemotron 3.5 Embed 8B Q8_0** on the RTX 5080 using the project's prefix format, mean pooling and normalized text embeddings. The local server was stopped after testing. Each of the 12 Assembly questions has one to three connected pages and at least one distractor containing both names without the requested connection. The test sends text only. All variants of 4.0 use identical indexed text for a given width. The last two hybrid rows use identical query and document vectors.

| Retrieval method | Correct first at 1,600 | Correct first at 800 | All required in first three at 1,600 | All required in first three at 800 |
|---|---:|---:|---:|---:|
| 3.4.2 original OCR and hybrid ranking | 4/12 | 3/12 | 4/12 | 3/12 |
| 4.0 text vectors alone | 5/12 | 6/12 | 9/12 | 9/12 |
| 4.0 keyword ranking without paths | 9/12 | 9/12 | 10/12 | 10/12 |
| 4.0 hybrid ranking without paths | 6/12 | 5/12 | 10/12 | 10/12 |
| 4.0 hybrid ranking with paths | 12/12 | 12/12 | 12/12 | 12/12 |

The same 12/12 result was obtained offline with keywords and paths. The measured relationship provided the improvement on these narrow questions. The results do not establish how well semantic search works for paraphrases, unseen artwork or photo-only queries. These experiments did not use a reranker, image vectors or the answer model.


## Inspect a single failure

1. Ask `Search: Which diagrams contain both Alder and Elm?` on the separate Assembly benchmark. Check pages 15, 16 and 22. If a page is absent, inspect its indexed labels and the ranks before adjusting the vision model.
2. Ask `Trace: Assembly.pdf slide 22`. Check **Alder–Delta**, **Elm–River** and **Yew–Lake**. The command requires one permitted PDF-backed slide. It skips the planner, embedding, reranker and reader. Coordinates are percentages from the top left. Endpoint order carries no direction.
3. Ask `High: In Assembly.pdf slide 22, match Alder, Elm and Yew to their other endpoints.` Look for **connector check** in the effort summary. Repeat without the slide number using the visible code R444. If only the unpinned answer fails, compare the first page read and the final citation.
4. For the seven-slide demo, use `Trace: routing.pptx slide 2`. The Saffron S-223 to Juniper S-233 route has a possible arrowhead at Juniper. In the separate [handoffs example](tests/handoffs.pptx) Cedar ends at a divider. Leave it unresolved.

[See the icon crossings](docs/crowded-trace.png) · [See the ambiguous landing](docs/handoffs-trace.png)

To inspect your own slide locally, use the original filename and visible slide number. Run this from the upgraded project containing your packaged library.

```sh
sh package.sh --extract data/packages/slide_pilot_vision_library \
  --deck 'Your file.pptx' --slide 12 --trace
```

The same command accepts a packaged `_data.json` in place of the folder. It creates a private, randomly named directory beside the package, containing `paths.json` and a PNG per group of up to six measurements. There is no PNG if there are no measured paths. Omit `--trace` to export the plain slide. Protect these files like the originals. This workflow needs neither a live reader nor a WebUI installation.

## Assembly regression results

The same 24 flattened diagrams were packaged from two different source widths. For the baseline I used the same PDFs, Tesseract installation and question files with the 3.4.2 packager and ranking code. A pair query is counted correct only if **every** required page occurs in the first three results. Each needs two or three pages.

| Offline metric | 3.4.2 at 1,600 | 4.0.0 at 1,600 | 3.4.2 at 800 | 4.0.0 at 800 |
|---|---:|---:|---:|---:|
| Exact endpoint words in page text | 32/108 | 108/108 | 25/108 | 108/108 |
| Code queries with the correct page first | 24/24 | 24/24 | 24/24 | 24/24 |
| Both-label queries with all pages in top three | 2/14 | 14/14 | 0/14 | 14/14 |
| Correct label on the detected region | — | 108/108 | — | 108/108 |
| Measured undirected links | — | 43/43 | — | 43/43 |
| Unsupported assignments withheld | — | 9/9 | — | 9/9 |
| Entire page graph correct | — | 24/24 | — | 24/24 |

Dashes indicate no corresponding automatic geometry output in the prior Pipe. The geometry run used the packaged PDF, the production 4,800-pixel render limit and the packaged OCR. The scorer compares results to the answer key **after** measurement. Neither expected regions nor target names were supplied to the production path. No unlabeled traces occurred in that run. Direction is scored separately in the PowerPoint tests. The simple nearest-target control got 13 of 43 links right and only 5 of 24 complete pages right. It is a deliberately weak control, independent of the prior reader.

The 16 initial and eight harder fixtures were all used during development. Treat these as regression results. They include near-identical layouts, faint and one-pixel lines, bends, reversed routes, icon captions, bare words, multiple crossings, gaps and near misses. A separate test crosses two faint lines from captioned icons with white cutouts to bare labels. Other tests exercise rotated or cropped PDFs, invisible strokes, marked junctions and disagreements between reads. On the exported PowerPoints, the check found the four unambiguous assignments in handoffs and flagged Cedar. On each of three routing slides it found 15 arrow paths with candidate tips.

### Randomized tracing under compression

The stress test supplies the rectangles and shuffles the targets. It isolates line tracing from OCR and region detection. Each run has 50 pages at each density of two, four and seven connectors. Every page also has a disconnected source. All use 800-pixel input from 1–3 pixel strokes drawn at 1,600. Repeated compression settings on the same seed reuse layouts.

| Layout and seed | Correct connections | False links | Entire pages correct | Disconnected sources withheld |
|---|---:|---:|---:|---:|
| Straight, 81273 | 650/650 | 0 | 150/150 | 150/150 |
| Orthogonal bends, 81273 | 650/650 | 0 | 150/150 | 150/150 |
| Straight, JPEG 70, 81273 | 650/650 | 0 | 150/150 | 150/150 |
| Orthogonal bends, JPEG 70, 81273 | 645/650 | 0 | 145/150 | 150/150 |
| Orthogonal bends, JPEG 55, fresh seed 8675309 | 629/650 | 0 | 135/150 | 150/150 |

In the last run 21 paths went unassigned. Even with only two connections per page, 11 of 100 were missed. Compression and stroke visibility deserve attention alongside density. The fixed-suite control using only shuffled boxes at 800 pixels found 41/43. It missed the two bare-word endpoints on Q-248. Production also detects the region type, which gives bare text a slightly larger facing-distance allowance.

## What the reader receives

- **Vector pages** use top-level PDF strokes, transformations, crop and rotation, arrowhead shapes, nearby text and image bounds. The check samples the rendered page for visible support. It joins compatible segments at uniquely matching ends and treats a shared divider as ambiguous.
- **Flattened pages** use the rendered pixels when a vector route is unavailable. A single full-page scan can be traced at its source resolution. Card interiors, compact icons and OCR regions are identified. Each icon and caption must be a clear match in both directions. The tracer removes nodes, thins the remaining strokes and follows continuous branches. At crossings it checks the direction through the crossing. Dense straight-line groups require reciprocal matches and visible support along each proposed route. Branches and near ties can cause abstentions.
- **High** uses the selected page before provider resizing when available. A matching question can trigger an independent check even after a confident first answer. One image shows the full page above up to six prioritized routes. Each route has an unmarked crop of each end and a highlighted middle panel. The prompt includes up to 24 measured pairs, with nearby labels marked as untrusted. Earlier guesses stay out of the verification request. When both answers use Item/Finding tables, explicit uncertainty withdraws a previous guess, disagreements stay unresolved and omitted rows survive. A valid free-text revision can replace an earlier free-text answer.
- **Cost** stays within the existing High deadlines, image budget and detail count. The check uses one detail slot if it sends a sheet. With no measurable paths, the normal reading strategy continues. Matching uses English keywords. Low, Medium and two-slide comparisons skip this check. Text-first High needs an actual visual read. An explicit skip can still bypass verification. Use `HIGH_CONNECTOR_CHECK=false` for a comparison run.

## Reproduce offline

Use the existing Slide Pilot packaging image with Docker or Podman. See [the project instructions](README.md) for setup. The audit runs with networking disabled and creates a new directory under `data/diagnostics/`. It uses synthetic files only. It leaves your deck and production package directories alone.

```sh
sh run_diagram_audit.sh
sh run_diagram_audit.sh --field
```

The second command builds the photo deck, exports it with LibreOffice, generates the two flattened PDF copies and scores all 36 pages. Its `field/` directory contains a separate folder-mode test Pipe. The native reference PDF and answer key stay outside `decks/`. Use `python3 field_benchmark.py --library PATH` to rescore an existing Field folder or Data JSON.

The first command also runs `path_benchmark.py` offline. To repeat the live embedding comparison on Assembly only, set the approved embedding environment and run `python3 path_benchmark.py --library PATH --live` for each generated Assembly folder. This sends all 24 page texts and 12 questions to the embedding endpoint. Without `--live` it uses keywords alone.

For each width, inspect `source-WIDTH/codes.log`, `labels.log` and `endpoints.log`. The sibling `source-WIDTH-known.log` isolates the tracer with supplied boxes. Only `decks/Assembly.pdf` is indexed. Keep `answers.json`, `predictions.json` and the CSV files outside every slide library.

From a Python environment with [the project dependencies](requirements.txt), reproduce individual checks as follows.

```sh
python3 diagram_benchmark.py --width 800
python3 diagram_stress.py
python3 diagram_stress.py --elbows
python3 diagram_stress.py --jpeg-quality 70
python3 diagram_stress.py --elbows --jpeg-quality 70
python3 diagram_stress.py --elbows --jpeg-quality 55 --seed 8675309
python3 -m unittest discover -s tests
```

Use the packaging environment for the full integration suite. Some tests skip when LibreOffice, Tesseract or the bundled demo files are missing. To score another system, fill in every entry in a copy of `predictions.json` using lists of pairs, including all competing guesses. Use `[]` for no match. Run `python3 diagram_benchmark.py --predictions PATH`. Extra links count against precision and exact-page accuracy.

## Replay the reader and reranker

1. Install an isolated **Diagram Benchmark** test Pipe. For the separate benchmark ZIP, import `slide_pilot_benchmark_data.json` first and keep that Filter disabled and non-global. Then import `slide_pilot_benchmark.json`, restrict access and set the reader to the approved Inkling deployment. Alternatively install the folder package produced by the offline audit. Use one storage mode per Pipe ID. The prebuilt benchmark uses keyword search.
2. For a hybrid comparison, use a separate project directory with only the synthetic `Assembly.pdf` under `decks/`. Build with the existing approved Nemotron embed settings and `sh package.sh --hybrid --id slide_pilot_benchmark_hybrid --name "Diagram Benchmark Hybrid"`. Configure the same registered embedding model on that Pipe. Compare the reranker disabled and enabled. Keep the reader and question set constant.
3. Use a separate shell environment with `CHAT_BASE` pointing to the Open WebUI API base that accepts `/chat/completions`, `CHAT_MODEL` set to the installed test Pipe ID, and `CHAT_KEY` set to its WebUI access token. Supply the token privately and check all three values together. The client reads missing values from the working directory's `.env`. Give `TIMEOUT` enough room for High and retrieval. The dry run reads no credentials.
4. Run from the project directory. Start with one case. Only `--live` transmits synthetic questions. The installed Pipe may send images and text to its configured providers. A full three-repeat run makes 258 top-level requests including the 14 multi-page queries, plus internal provider calls.

```sh
python3 reader_benchmark.py --mode all --case R-351 --repeats 3
python3 reader_benchmark.py --mode all --case R-351 --repeats 3 --live
python3 reader_benchmark.py --mode labels --repeats 3 --live
python3 reader_benchmark.py --mode all --repeats 3 --live
```

The companion **Field diagram trials** package uses the same two-Function installation steps with `slide_pilot_field_data.json` and `slide_pilot_field.json`. Alternatively use the folder-mode Field package. Set `CHAT_MODEL` to the Field Pipe ID and run the following from the project. The test includes the subject vocabulary and asks about the actual pictures. It sends no destination key. The three full pinned runs cost 108 top-level requests combined.

```sh
python3 reader_benchmark.py --field Field.pptx --mode all --case 77-B --repeats 3
python3 reader_benchmark.py --field Field.pptx --mode pinned --repeats 3 --live
python3 reader_benchmark.py --field Pixels1600.pdf --mode pinned --repeats 3 --live
python3 reader_benchmark.py --field Pixels1000.pdf --mode pinned --repeats 3 --live
```

`search` scores unique codes, `labels` scores all required pages, `pinned` fixes the correct page and `auto` tests the complete question. The strict reader scorer expects a two-column Markdown table, exact endpoint names and the correct slide citation. A formatting error can lower the score. Compare incorrect links, missing rows, unsupported assignments, source failures, fully correct pages and changed outputs across repeats. The last count measures changes in scored ranks or findings and grounding, independent of stylistic wording.

Start with `HIGH_FULL_PAGE_FIRST=true`, `HIGH_DETAIL_RETRIES=2` and the existing 4 MiB budget. Repeat with the connector check off, then on, using the same questions. If unresolved items still need both a close-up and a return to the full slide, test three detail passes. Spend more only when the pinned result improves without increasing false links. If the pinned answers are good but search fails, prioritize OCR and candidate ranking. A Docling comparison would be most useful on the remaining missing or misplaced text regions, using coordinates mapped to the same page.

## Remaining risks

Thin strokes can disappear during source compression. Extra model calls cannot restore absent pixels. Unframed photos, textured backgrounds, irregular dashes, curved paths, very dense networks, nested PDF forms, multiword captions and mixed vector/raster artwork need separate evaluation. Once a vector route is found, a page's raster routes are not merged into it. The separate renderer supplies pixels only. Detection limits may suppress complex pages. A missing trace never establishes disconnection. A possible arrowhead still needs inspection.

Before relying on a private library, reserve unseen examples from several decks, including similar pages with different connections, and have the intended answers marked before running them. Score retrieval, pinned reading and automatic answers separately. Count a wrong connection more seriously than an explicit unresolved item. Preserve ambiguous and disconnected cases in each run.
