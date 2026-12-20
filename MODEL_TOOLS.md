# Slide Pilot 4.1.0 | General retrieval and model tools

> Historical results for the version named above. For current defaults and installation, see the [Auto guide](AUTOMATIC.md).

Five reviews found a real bias toward diagrams. A chart could acquire false paths, words like “between” could promote unrelated pages, and a single irrelevant path could add a planning call. The earlier diagram tests also made it easy to confuse correct measurements with successful answers. This release separates page selection, evidence extraction, tool use and answer quality.

**Scope of the evidence.** All test presentations are synthetic. The embedding runs used a local Nemotron 3.5 Embed 8B Q8_0 instance. The visual tool runs used real packaged sources and scripted choices. Inkling and the 1B reranker were unavailable here. Autonomous tool selection, response accuracy and reliable abstention on real presentations remain unverified.

## What the five reviews changed

| Review | Failure found | Change and check |
|---|---|---|
| Everyday retrieval | A chart trend, percentage point comparison, reimbursement policy, fiscal year and margin question each ranked the intended page seventh behind six decoys. Even a simulated perfect reranker could not fix the protected ordering. | Reserve relationship boosts for explicit links or requests to find both labels. Avoid treating fiscal years as station identifiers. All five now rank first in these targeted tests. Preserve exact title, identifier and genuine connection controls. |
| General visual reading | A line chart could trigger a redundant diagram check. The High reader had dedicated diagram actions but lacked equivalent controls for tables and screenshots. | Add text inspection and arbitrary one or two region views to High. In scripted tests a chart, table, photo and screenshot each finished on their first sufficient read. |
| Ordinary decks | The old suite supplied page codes, constrained output and repeated layouts. It could miss errors on headings, hidden pages, footnotes and version comparisons. | Add two editable decks and 33 natural questions. Freeze the questions before ranking, include unanswerable cases and count all pages needed for each answer. |
| Cost and false paths | The early diagram indexer found three false connections across a line chart and a column chart. It also spent time on extra OCR and geometry on text pages. | Inspect the native PowerPoint object types first. Ten of eleven visible pages skipped speculative tracing. Zero paths were indexed on the ordinary decks. |
| Evaluation | One correct page could hide a missing comparison source. An answer could repeat tool names or contradict its own table. | Count all required sources, separate choices in the effort log from automatic checks, require exact source sets, and withhold whole-table credit for extra prose. Record unsupported questions separately. |

The five adversarial ranking examples are regression tests built to isolate specific failures. They are separate from the 33 questions. Keyword search still misses synonyms when the words have no overlap. Preserving a good candidate list matters because tools and reranking cannot guarantee recovery from an early miss.

## How the model chooses evidence

A user asks a normal question. The Pipe exposes [read-only tools](README.md#automatic-document-tools) directly to the configured model. The model can finish after one read. No new service or user commands are required.

1. **Find pages.** Rank visible pages using text, OCR, titles, identifiers, optional embeddings and relevant relationship evidence. When Auto planning applies, the model can search, browse outlines, check excerpts or inspect several references before choosing one page or a pair. An indexed graph by itself no longer triggers planning. File scope and pins remain enforced.
2. **Check the source.** The default High reader starts with the whole page. It can use `read_page_text` for a paginated excerpt or `inspect_region` for original pixels from one or two areas, such as a legend and the values it explains. A single image keeps the overview with the close-ups. Positions are percentages of the original page from the top left. Text-first reads have a separate `render_slide_region` tool using fractions.
3. **Investigate a diagram when useful.** The planner can call `find_connections` across the allowed pages. The reader can locate unnamed subjects with `inspect_endpoints`, focus `trace_connections` by location or caption, and check faint lines with `inspect_strokes`. A gap, shared trunk or unclear junction can leave an endpoint unresolved. A path alone does not establish direction.
4. **Bound the work.** Page tools share the same deadline and two additional reads by default. The Pipe validates arguments, rejects duplicates, bounds the measurement history, and can try a smaller view or validated JSON when a provider rejects a request. It keeps previous model guesses out of later evidence. A connection question may still trigger an automatic check if a pass remains. The effort log distinguishes this check from model choices.

Turning off `HIGH_CONNECTOR_CHECK` leaves the two general page tools. Setting `HIGH_DETAIL_RETRIES` to zero disables page tools and detail review. `DOCUMENT_TOOLS=Off` bypasses the planner. Two-page comparisons use the text-first comparison path. More than two explicitly pinned pages require a narrower selection.

## Ordinary PowerPoints

[Preview all 11 visible pages](docs/ordinary-preview.png) · [Operations](tests/ordinary/decks/Operations.pptx) · [Archive](tests/ordinary/decks/Archive.pptx) · [Questions and grading key](tests/ordinary/probes.csv)

The tests include summaries, two charts with the same title, native tables, a screenshot, footnotes, parallel text columns, repeated vendors, conflicting reporting periods and a release slide after a hidden draft. The draft and its text must stay out of the index. Of 33 questions, 25 require one page, two require several pages of one file, one spans files and five lack support. No question supplies file names, pins, tool instructions or an answer format. The questions were written after reviewing the slides and extraction diagnostics and frozen before ranking.

| Retrieval test | Correct first on single-page questions | All required in top three | All required in top five | Unsupported with candidates |
|---|---:|---:|---:|---:|
| 3.4.2 keywords, 11 pages | 24/25 | 27/28 | 28/28 | 4/5 |
| 4.1 keywords, 11 pages | 24/25 | 27/28 | 28/28 | 4/5 |
| 4.1 keywords and Nemotron text, 11 pages | 25/25 | 28/28 | 28/28 | 5/5 |
| 4.1 keywords, 78 pages | 24/25 | 27/28 | 28/28 | 4/5 |
| 4.1 keywords and Nemotron text, 78 pages | 25/25 | 28/28 | 28/28 | 5/5 |

The top five keyword lists on the 11-page fixture were identical across 3.4.2 and 4.1. The paraphrase “round-the-clock support” ranked the table containing “24 hours” fourth with keywords and first with embeddings. Text vectors on their own also placed all required pages in the top three. The 78-page pool adds the seven demo pages, 24 Assembly pages and 36 Field pages. These are largely unrelated distractors. This test cannot establish performance on hundreds of similar decks.

A retrieved candidate can be irrelevant. **None of the five unsupported cases has a verified reader outcome here.** Treat a plausible answer to one of these as a failure even if the Pipe cites the nearest page. A correct source also leaves chart arithmetic, row alignment, version choice and units to be checked.

### Indexing cost

On these 11 slides a single cold build with OCR took 4.44 seconds on 3.4.2, 8.49 seconds with unconditional diagram processing and 4.96 seconds with the native object check. Without OCR the latter two took 4.35 and 1.53 seconds. Cached runs took about 4 milliseconds. These are local timings of a small build. They exclude reader inference and are unsuitable for predicting service latency.

The shortcut applies to recognized text boxes, placeholders, native tables and charts. Photos, groups, connectors, SmartArt and unfamiliar objects keep full analysis. Elements inherited solely from a slide master can escape this check. An exported PDF lacks the same native object metadata. A separate PDF line chart still produced a spurious measured route when forced through tracing. Its ordinary question completed without invoking a diagram review. Rebuild old libraries to apply the native checks.

## Difficult photo diagrams

[Source example](docs/field-hardest.png) · [Actual subject crops](docs/field-subjects.png) · [Actual path review](docs/field-tool-paths.png) · [4.0 baseline and scoring](DIAGRAM_AUDIT.md)

The second pass samples local contrast and continuity from the source, checks plausible turns and landings, rejects ambiguous crossings and tries to recover rotated or split captions. It runs during inspection. Extra candidates remain local to the page read. A new index is unnecessary for this second pass.

| Source | Correct paths, index → tools | Path and both captions exact, index → tools | Complete graphs after tools |
|---|---:|---:|---:|
| Editable deck exported to PDF | 42 → 42 of 43 | 34 → 34 of 35 | 11/12 |
| Flattened at 1,600 pixels | 30 → 35 of 43 | 16 → 20 of 35 | 6/12 |
| Flattened at 1,000 pixels | 25 → 30 of 43 | 8 → 15 of 35 | 5/12 |

Each rendering had zero extra paths and 17/17 unsupported matches withheld. All 108 photo placements per rendering were covered by the first nine crops on each page at intersection over union of at least 0.5. This measures location only. A model still has to recognize each subject. The 12 pages reuse nine photographs and two layouts. The algorithm was developed on these cases and the flattened versions share the same artwork. Repeated captions contribute more than once. Treat this as development evidence.

In a scripted replay of the exported Pipe on Pixels1600.pdf slide 10, the model stub requested subjects and then routes near the upper left. The tools recovered the forklift to dome and hydrant to turbines links. The dashed pallet to pump route was missed. Compression remains a failure mode. In a separate JPEG quality 72 control even a valid crossing was withheld. The review left all 43 Assembly paths unchanged at each of two resolutions. Keyword and path retrieval kept every required page in the first three on 12/12 path and 14/14 co-occurrence queries at each resolution.

## Reproduce the study

Use the source package for the scripts. Set `B` to the unpacked benchmark directory. The Data JSON files work offline. The test libraries contain no answer keys. Keep scores, questions and keys outside any directory you index.

```sh
B=/path/to/unpacked/benchmark
G="$B/imports/General/slide_pilot_general_data.json"
A="$B/imports/Assembly/slide_pilot_benchmark_data.json"
F="$B/imports/Field/slide_pilot_field_data.json"
(cd tests/ordinary && sha256sum -c probes.sha256)
python3 general_benchmark.py --library "$G"
python3 general_benchmark.py --library "$G" --distractor dist/slide_pilot_demo_data.json --distractor "$A" --distractor "$F"
python3 path_benchmark.py --library "$A"
python3 field_benchmark.py --library "$F" --tools
python3 -m unittest discover -s tests
```

To build a new ordinary library in an environment with LibreOffice and Tesseract, run `python3 general_benchmark.py --prepare new-test-directory`. The original editable decks are included. Regenerating them with `tests/ordinary/build_decks.py` is optional and needs python-pptx, XlsxWriter, Pillow and DejaVu Sans.

Add `--embed` to a general ranking command only with an approved embedding configuration. It transmits indexed test text and questions to the configured embedding service. These runs used the project's prefix mode, normalized mean-pooled text vectors and no image vectors or reranker. The live reader test is separate.

### Validate autonomous choices on a test server

Use the matching isolated Pipe and the [WebUI test connection instructions](DIAGRAM_AUDIT.md). Each live test sends the synthetic questions to the selected Pipe, which can call its configured providers. Retain outputs privately. Run the first command against General, then switch to Field for the second.

```sh
python3 general_benchmark.py --library "$G" --live --repeats 3 --include-replies > general-reader.json
python3 reader_benchmark.py --field Pixels1600.pdf --mode natural --repeats 3 --live
```

The first replay logs sources, explicit abstentions, elapsed time and tool choices for 99 answers. The optional replies allow manual grading against the CSV. Inspect the answer body for correct values, units and support. Source footers show which pages the Pipe reported and can appear even when a reader abstains. The Field replay omits effort and tool hints but still names a file and assembly code and asks for a table. Use the ordinary suite to check open wording.

For a release decision, keep unseen decks from several authors separate by family, including dense financial tables, multilingual slides, annotated screenshots and pasted PDFs. Record the same questions with normal tools, with diagram checks disabled and with all detail passes disabled. Compare accuracy on answerable items, incorrect confident answers, correct abstentions, repeated-run disagreement, provider calls and median and tail latency separately for each family. A gain on familiar diagram templates should never mask new failures on ordinary questions.
