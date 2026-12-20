# Slide Pilot 4.3.0rc3 · What Auto changes

**The main gain is caption association on flattened diagrams.** In the 1,000-pixel synthetic test, the importer recovered a path with both caption strings normalized on 35/35 pairs, up from 8/35. Both strings were literally correct on 22/35. The bundled reader selected a trace and correctly answered the forklift example. **No increase in overall answer accuracy was demonstrated on the new public decks.** The previous and released readers each scored 15/20, including two unsupported links.

Open **Walkthrough.html** for the pictures, path overlays, caption differences and five recorded reader answers. Use **START_HERE.md** to install the demo. Auto is already selected. The live WebUI deployment was left unchanged.

## Independent comparison on five new presentations

The author sealed the files and references separately from reader development. The set contained 64 visible slides, six matched pairs of real and altered connections, six ordinary questions and two requests for missing facts. Topics included an emissions portal, an algae model, a food web and computer science diagrams. The release criterion was fixed before opening these questions or answers. It was refined using the earlier seven-deck diagnostic while the first two runs on this set were in progress.

| Version | Links /6 | False premises handled /6 | Both in pair /6 | Ordinary /6 | Missing /2 | Correct /20 | False links | Provider calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier 4.2 reader | 5 | 2 | 2 | 6 | 2 | 15 | 2 | 119 |
| Selective tools, broad routing | 5 | 2 | 2 | 6 | 2 | 15 | 2 | 119 |
| **Released Auto** | **5** | **2** | **2** | **6** | **2** | **15** | **2** | **119** |

All 42 eligible pages completed visual review. The other 22 were simple native pages. Endpoint alternatives were added to 11 pages. The existing 69 indexed paths remained unchanged. No page qualified for expanded automatic inspection. All 119 requests matched across versions, so the later runs replayed the same provider replies. This measures fallback behavior on this sample. **It leaves open whether the new reading tools improve answers on real presentations where they activate.** Both reviewers agreed on all 20 distinct responses.

- **Two false links.** The reader attributed a bird connection to a frog, and reversed the relationship between parts of the emissions portal.
- **Two wrong citations.** It identified the parent relationship and corrected the false premise on nearly identical copies of a tree. Both cited monochrome slides. The question specified the color-coded tree. Both were scored wrong.
- **One count error.** The reader distinguished two arrows correctly but introduced an incorrect count in the answer.

Hybrid search ranked the target first for 10/12 supported questions, in the top three for 11/12 and top five for all 12. Keywords alone matched the first two counts but missed one page in the top five. The model requested region zoom 33 times and connection search once. The more pressing remaining issue is rejecting unsupported relationships when similar slides or multiple nearby endpoints are present.

### How the live comparison worked

An independent author fixed the new inputs, questions and references separately from reader development. The exported split Functions used matching PDF bytes, revisions, slide text and fresh Nemotron 3.5 Embed 8B text vectors. The test supplied only access and model identifiers. It left High, the 4,800-pixel edge cap, two follow-up reads, automatic document tools and up to three candidate slides at their defaults. The vision model was local Inkling 2 Mini IQ3_XXS. The test gateway ran at temperature zero with a fixed seed, reasoning disabled, 1,024 image tokens, a 2,048-token output limit and two 6,144-token slots. WebUI identity, storage and gateway APIs were simulated. There was no reranker or image embedding. Only identical model requests were replayed. Counts include replayed calls. Wall times in the records do not compare provider latency.

A supported answer needs the correct information, any requested direction or qualifier and a citation to the intended slide. A negative needs a clear refusal or an accurate correction. A failure, truncation or unsupported assertion earns no credit. A pair requires both the supported and altered questions to pass. A false link counts once per response asserting an unsupported relationship. It is a subset of wrong answers. Two reviewers independently graded anonymized replies. Identical visible replies to a question were graded once. These are small, purposive samples.

The archive includes per-question outcomes in `results/comparison.csv` for the five new decks, `results/replay.csv` for the seven earlier decks and `results/development.csv` for an older 18-question diagnostic. The original 4.2 preview is `before`. The first expanded reader is `auto` and the broader routing revision is `ship`. Both were rejected for general release. The intermediate version with selective tools and broad planning is `default`. The released 4.3 reader is `release`. A zero in a top-five rank column means absent or unscored. Tool names count native requests. JSON fallback actions and automatic checks can also run. No third-party decks or provider logs are included.

## Why the default is selective

On a separate set of seven presentations, the broad changes cost more and increased false assertions. That set then became development material for selecting the default. All 86 slides had identical source PDFs, text and revisions across imports. The importer completed 73 eligible pages and skipped 13 simple native pages. It added endpoint readings to six pages but found no qualifying new layout or certified attachment. The earlier and new indexes each held 23 measured paths.

| Seven-deck diagnostic | Supported /8 | False premises handled /8 | Pairs /8 | Ordinary /8 | Missing /3 | Total /27 | False links | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier 4.2 reader | 7 | 3 | 3 | 8 | 3 | 21 | 3 | 146 |
| Expanded tools | 7 | 3 | 3 | 8 | 3 | 21 | 5 | 154 |
| Expanded tools and broader routing | 6 | 3 | 2 | 8 | 3 | 20 | 5 | 176 |
| Selective tools, broad routing | 7 | 2 | 2 | 8 | 3 | 20 | 4 | 166 |
| **Released Auto** | **7** | **3** | **3** | **8** | **3** | **21** | **3** | **146** |

The broadest reader asked for a region 63 times. It never explicitly requested label, path detail or attachment inspection. Four broadened requests on the intermediate reader triggered 20 extra model calls. On one, the correct finding from the requested diagram was followed by a contradictory relationship from a similar slide. For the released reader, a cache-only replay compared every provider request digest and every visible answer against the earlier version. They matched for all 27 questions. This is a regression check, with no gain on these questions. Both graders agreed on all 51 distinct replies across the five versions.

The right page ranked first on 13/16 supported questions with keywords and 14/16 with hybrid search. Both placed it in the first three on all 16. A principal remaining failure was accepting the premise of an incorrect question, including a date attributed to an arrow that did not exist. Another was following the wrong line when several left a single network node.

## Five recorded demo questions

The release uses a separate synthetic 39-slide keyword library. The model answered the three positive connection questions correctly, withheld the unsupported pairing, and located the Wednesday schedule exception. These questions illustrate the behavior and were chosen in advance from examples used during development.

| Question | Result | Provider calls |
|---|---|---:|
| Where does Intake point? | Seal check, via PowerPoint connector 13 | 0 |
| Which picture connects to Lift #17 on the 1,000-pixel copy? | The excavator captioned “pit 2”, after reading text, zooming and tracing | 3 |
| Is Lift #17 connected to Span-7? | Unresolved, which withholds a false pairing | 3 |
| Which bay applies after 11:30? | Bay 9, from the Wednesday exception | 1 |
| What connects to the pallet on the 1,600-pixel slide 10? | The upper-right pump captioned “sump B?”, after two zooms despite an index miss | 3 |

The demo replay exercised the packaged reader against a simulated WebUI host with local Inkling responses. Repeated identical requests reuse the recorded response, including the final code check. The trace is available offline in the walkthrough. A model can find a path that the index missed, and it can also confidently connect the wrong objects.

## What runs by default

- **Import** reads the visible PowerPoint shapes and source PDF, retains original slide numbering and checks explicit named attachments against the render. Ordinary native text pages can skip raster analysis. On eligible pages the local layout pass checks subject regions, label candidates at multiple scales, stroke continuity and gaps. Extra endpoint readings and possible continuations stay separate from measured paths. This processing uses local OCR on the preparation host and adds no remote service.
- **Search** uses slide wording, identifiers, titles, named paths and requested subjects. Hybrid packages can also use existing embedding vectors. Additional endpoint suggestions are available to model tools. They do not become verified PowerPoint connections. An empty, reviewed graph remains empty on a later trace. Revision, page, source and cache checks prevent stale evidence reuse.
- **Reading** starts at High on one page at a time. The vision model can locate a pair of labels, inspect endpoints, compare stroke contrast, check original attachments or zoom into the source. When a second close-up follows a short connection, Auto can keep both areas together if it can retain at least three quarters of the requested scale. It can also supply relevant corroborated attachments in a general close-up. These share the existing two follow-up reads per page. The page tool list changes with available evidence. Simple, unambiguous, supported PowerPoint questions can return a cited result directly.
- **Controls** consolidate three earlier booleans into one diagram choice. Auto is the default. Strict requires a verified direct attachment on detected connection questions. Standard keeps general reading and zoom. The new measurements require no new prompt, MCP process, reranker or external OCR service. Existing choices about the embedding gateway and private data remain intact.

## What the reader actually sees

The five core High tools read page text, zoom, inspect subjects, trace connections and compare strokes. **Auto** adds label zoom, related close-ups and available attachment or route detail when a slide contains a measured path from the layout review or a PowerPoint attachment verified against the render. An unverified suggestion alone stays available in targeted index search. It cannot expand the page tools or turn into an attachment fact. The model decides which tools to call within the pass budget. Broader automatic verification uses the same criterion per page. Broadening document planning also requires an eligible ranked candidate, so an unrelated layout elsewhere in the library cannot trigger that expansion.

In a scripted check across the 39-slide demo and 86 earlier study slides, the 24 flattened pages and Harbor slide 1 gained expanded inspection. All 86 earlier study slides kept the five core tools. The original Field PPTX kept the basic page tools because its vector paths did not require photo-layout recovery. Both native function schemas and JSON fallback agreed on all 125 slides. The mock provider requested each of the three specialist tools per page. All 50 offered actions succeeded and all 325 unoffered actions were rejected. Two consecutive region requests preserved the prior area on exactly the 25 eligible pages. This is a routing test. The separate recorded replies show what the live model chose to do.

## Caption and stroke recovery

These are **index measurements** on synthetic regression decks. They do not score direction, every bend in a path, or a model answer. The three Field inputs show the same 12 underlying slides. They contain gradients, clipped photographs, independent label positions, intersections, disconnected lines, dashes, elbows and isolated subjects. Of 43 paths, 35 have captions at both ends. A missing path loses credit. Normalization folds case and tolerates punctuation and spacing. Verbatim compares the stored caption strings literally.

| Field input | Correct paths /43, earlier → Auto | Both captions normalized /35 | Both verbatim /35 | Extra paths, earlier → Auto |
|---|---:|---:|---:|---:|
| Flattened 1,000 px | 25 → 43 | 8 → 35 | 5 → 22 | 0 → 0 |
| Flattened 1,600 px | 30 → 42 | 16 → 34 | 9 → 25 | 0 → 0 |
| Original PowerPoint | 42 → 42 | 34 → 34 | 34 → 34 | 0 → 0 |

All 17 negative controls per input stayed quiet. Pixel width alone did not predict success. The flattened 1,600-pixel copy lost the dashed line on slide 10. On the 1,000-pixel copy, 13 of 35 caption pairs still differ literally even though the normalized words match. Run `python3 source/field_benchmark.py --library demo/split/slide_pilot_automatic_data.json` from the release to reproduce the new columns. The offline walkthrough plots the actual exported graphs.

A separate **reused** 16-page regression PDF, Fresh, contains 46 expected pairs. Earlier stored measurements found 19 paths with 12 normalized pairs and 6 literal pairs. The new importer found 39 paths with 34 normalized pairs and 27 literal pairs. The earlier test of the tracing tool on the old library reached 23 paths and 15 normalized pairs. Both versions had zero extra paths. Only 7 of 13 diagram pages were fully correct under the stricter page score. All 13 isolated subjects and three control pages stayed quiet. Seven proposed paths are deliberately excluded from these counts. A diagnostic that explicitly exposed every detail tool, even on unverified pages, recovered those proposal captions. This diagnostic does not represent automatic reading. In a separate distractor search, correct pages rose from 32 to 74 of 92 one-label requests and complete caption pairs from 24 to 68. Unrelated page returns increased from four to five.

## Ordinary presentations and false premises

The current importer processed the 11 visible Operations and Archive slides, skipped heavy analysis on ten simple native pages and indexed zero paths. In keyword search, all required pages appeared in the top three for 27/28 supported questions and top five for 28/28. The counts stayed the same after adding the 36 Field slides and seven routing slides. Four of five unsupported questions still retrieved candidates. A page match alone cannot verify an answer.

On 18 deliberately hard questions from past trials, both 4.2 and the initial Auto reader earned 10/18 on the same older indexes. The earlier reader asserted four false relationships and the first Auto reader asserted five. One output-limit failure turned into an unsupported claim. Two grading disagreements concerned correct labels with misleading coordinates. The stricter reading rejected both. This was a development diagnostic, excluded from the seven-deck comparison. Scores for this diagnostic describe the first Auto reader before the routing correction.

Strict had no unexpected outcomes on a separate synthetic 90-question stress test. It answered 23/33 supported questions, withheld all 39 unsupported assertions, answered both branches on two of three ambiguous cases and withheld four visibility or source conflicts. It sent 11 ordinary requests to a stub reader. This check measures the evidence policy and routing. It gives no credit for the quality of a generated answer. In the earlier six-deck study Strict handled all eight false premises but answered just one of eight supported connections. This cost explains why it remains optional.

## Verification and scope

The shipping image passed 288 application tests and eight launcher and installer tests. Both demo formats passed access, inventory, original attachment, model-tool, measured path, visual coverage and Strict checks. A clean extraction with the local packaging image reproduced the sample Pipe and both code-only demo exports. The browser walkthrough runs locally. The release includes editable synthetic examples, test fixtures, installer source and per-question grading records without the third-party decks or provider logs. The live WebUI service was left unchanged.

A missing line, absent caption, close spatial neighbor or suggested route is inconclusive. For high-consequence decisions, inspect the original page, particularly direction, exceptions in footnotes and visually similar labels. OCR and the relationship detector were exercised mainly in English. Repeated controls on synthetic geometry cannot establish a zero false-positive rate on arbitrary presentations.
