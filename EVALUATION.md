# How to judge the pilot

## Begin with a mix of ordinary presentations

Start with the [4.1 study and reproduction commands](MODEL_TOOLS.md). Index only [the two ordinary decks](tests/ordinary/decks). The [33 questions and manual answers](tests/ordinary/probes.csv) stay outside the library. Ask each question as written without a prefix. Compare the right source pages, the answer, unsupported claims and the tools used. A price comparison needs evidence from both periods. Finding the right chart leaves the series, units and calculation to be checked separately.

Repeat with unrelated diagrams in the retrieval pool. A spurious chart connection, an unnecessary reread or a lost source on a non-diagram question counts as a regression. Keep the five unsupported cases in their own report. Use unseen decks from different authors for a final check and keep related revisions together when splitting the test set.

## Check diagrams separately

For diagrams, start with the [4.0 baseline](DIAGRAM_AUDIT.md). Run `sh run_diagram_audit.sh` to separate OCR, ranking, region localization and line tracing at two source resolutions. Run `sh run_diagram_audit.sh --field` for cropped photographs, irregular captions, multicolored gradients and overlapping paths built from separate line objects. Use `reader_benchmark.py` to measure repeated WebUI results on an isolated test Pipe.

Index the examples directory, then run the following questions individually. Keep this file out of the index. The two decks contain seven original synthetic slides. The arrows are intentionally different even though the labels repeat. For a comparison, pin both slide numbers in one question.

| Question | Evidence to find | Expected result |
|---|---|---|
| Which diagrams contain both Quartz and Archive? | flows.pptx 2 and 3 | Both are necessary |
| Which box does the arrow point to? | Pin flows.pptx 2 | Archive |
| Which box does the arrow point to? | Pin flows.pptx 3 | Quartz |
| Does Quartz always send to Archive? | flows.pptx 2 and 3 | No. Slide 2 goes to Archive, slide 3 to Quartz |
| At Canyon depot, where does Saffron route a label mismatch? | routing.pptx 2 | The red arrow points down to Juniper, S-233 |
| At Alder depot, what is the direction of the label mismatch exception? | routing.pptx 1 | Juniper to Saffron |
| At Marlin depot, where does the manual check arrow point? | routing.pptx 3 | From Scale down to Scanner |
| At Canyon depot, where does a package go from Dock D if the gate is closed? | routing.pptx 2 | Up to Dock C |
| What is the daily parcel capacity of Canyon depot? | No capacity given | Unsupported. Zone numbers and station codes are not capacity |

Record each case in [scores.csv](scores.csv) privately. Use `Search:` to check the top five, then pin the expected slide, then ask without pinning. Preserve the original wording. If the ranking is good and the pinned read fails, render the source with `--extract` and check provider image scaling. Verify the direction of each arrow against the source. Record wrong answers and unnecessary refusals separately.

## Measure retrieval separately from comprehension

Use a private CSV with the columns in this example. Use the actual filenames and slide numbers, leave slide numbers out of the questions and keep expected answers out of search text.

```csv
question,expected_deck,expected_slides
What does the S233 label point to?,routing.pptx,2
Which diagrams contain both Quartz and Archive?,flows.pptx,2|3
```

```sh
python3 package_model.py --evaluate dist/slide_pilot_demo_data.json --cases cases.csv
```

In folder mode, supply the generated directory as the package argument, for example `data/packages/slide_pilot_vision_library`. The same directory works with `sh package.sh --extract`.

The command reports how many questions have **all** required slides in the first one, three and five results. It runs the keyword and identifier baseline entirely offline using SQLite FTS5. It never reads gateway credentials, calls either model or prints private questions. Version 4 packages include explicit relationship matches in this offline ranking. For a separate comparison without those matches, use `path_benchmark.py` with the synthetic Assembly library. It does not measure Nemotron. For live hybrid ranking, send `Search: <question>` for each case, record the actual positions, then compare the top-three coverage with the offline results. If a package contains image vectors, the report shows the image rank separately from the text rank.

Test three stages independently. First, compare coverage on unpinned search. Second, score a pinned whole-slide read against the known answer. Third, score an unpinned High answer and verify that the cited evidence actually supports it. Include answerable lookalikes and questions with no answer. Track false answers alongside abstentions. Keep separate held-out decks for final evaluation.

A small regression check on the bundled synthetic decks used the 48 distinct station codes from the three routing slides. With the template `What does the S233 label point to?` and each code's hyphen removed, top-one keyword retrieval rose from 16/48 in 1.5.6 to 48/48 in 1.6.0. The original hyphenated form stayed at 48/48. This measures spelling normalization on a known fixture only. It gives no estimate of visual reasoning accuracy or the private corpus's embedding quality.

## Verify effort, progress and grounding

1. Save Medium in chat Valves. Ask a pinned question, send a one-off `High:` question, then repeat the original question. Check that the final turn returns to Medium.
2. Try an unpinned High question that requires a second candidate. Check that the timer carries over to the second slide, the final answer cites its source and the expanded effort summary lists both attempts. Reload the chat and check that no timer entries remain.
3. Test Stop during a long read. Confirm the counter stops and the next question starts from zero.
4. Keep a set of unseen examples, including flattened diagrams, dense tables, screenshots, PDFs and unanswerable questions. Decide the correct answers in advance. Score only fully supported answers as correct.

The optional [handoffs.pptx](tests/handoffs.pptx) is a regression example only. Add it to a test package to check whether the model can follow overlapping strokes. The expected placements are Alder in Build, Birch in Design, Dahlia in Release and Elm in Review. Cedar ends at the divider between Build and Test. Keep this answer key outside the package.

## Check automatic retrieval and reranking

- Repeat the same `Search:` questions with `RERANK_MODEL` blank, then with it configured. Compare first-place accuracy, top-five coverage, fallback rate and latency. Use quoted titles, lookalikes and a diagram with little text. Check the initial rank and reranker rank separately. The reranker cannot recover a slide outside its initial 25.
- Ask “Compare the destinations in flows.pptx and routing.pptx.” Expand the effort summary to see which retrieval tools the model chose. Check that each citation names the right file. Compare with a pinned pair to isolate selection errors.
- For a known first-page miss, use High and inspect the second citation. A tool search can discover pages outside the initial candidate set. Compare the same question with `DOCUMENT_TOOLS` set to Auto and Off. Record any case where planning displaced a correct candidate.
- Run an exact-title lookup and an explicitly pinned read. Verify that the pinned read makes no planner, embedding or reranking requests. A successful mock integration verifies the request sequence. Measure selection quality separately on real questions and your actual providers.

## Evaluate visual detail recovery

Use a slide with a verified fine feature such as a small legend entry or a thin line. Pin that slide and run the same question at High with `HIGH_DETAIL_RETRIES` at 0 and then 2. Both should show **full page first** with the same input dimensions. Use Low for a title question to check **extracted text only**. Compare the answer to the original file. A more confident answer without the correct mapping counts as a failure.

Repeat unpinned when the correct slide ranks second. Check the expanded effort summary for a same-slide retry before any later candidate, including the full resolution or a region rendered directly from the PDF. A confident matching answer can still trigger the connector check. Disable `HIGH_CONNECTOR_CHECK` to isolate the ordinary zoom behavior. A missing topic or an unrelated caveat alone should not need extra reads. Record extra time, correct recoveries, new errors and unresolved cases. Include both editable diagrams and screenshots.

Use a known question whose evidence spans opposite edges of one slide. Check the reported crop percentages. When the reader requests two distinct close-ups in succession, look for `continuous region` or `retained`. If a close-up cuts off the path, check for a larger region, a whole page or overlapping coverage. Check the answer against the original endpoints. Neither status proves that the provider preserved the submitted resolution or that the model read the visual relationship correctly.

If a provider rejects `full coverage` with a generic HTTP 400 or 422, look for a second entry under the same detail number. It should show `single image` with the overview and the identified close-up, or `single whole page` when the reader gave no clear location. Confirm the side or region matches the unresolved evidence and verify the final claim against the original file.


For a diagram with several items, mark each correct destination, wrong destination and unresolved item separately. Test a horizontal path, a tall path, diagonals and a path that crosses the whole page and doubles back. Try a source with a genuinely missing endpoint as a negative control. With the same pinned question, compare `HIGH_DETAIL_IMAGE_MIB=4` and a known accepted larger budget. Record the actual dimensions, encoded size, rejections and correct matches. A smaller payload or a successful request alone does not establish better visual comprehension.

## Test relevance and partial findings

For a path that leaves a close-up, allow at least two High detail passes. If the reader requests the full page after a crop, check for **full-page trace** with a single image in the effort summary. Verify the actual endpoint against the original slide. Record whether previously supported answers survived and whether the trace changed the disputed match.

1. Repeat an unpinned High question three times with the correct slide ranked second. Record the order of slides reached, **full page first** dimensions, follow-up views, final source and verified correct answers. A direct skip after the first image should cost no detail passes. An unproductive closer look should stop further details.
2. Pin the correct slide and repeat. Separate failures to reach the slide from failures to interpret the slide. Compare the actual dimensions with the unpinned runs. Keep the PDF revision, model, question and settings fixed.
3. Use a known inventory with items on opposite sides of a diagram. Check that a matching task carries supported rows into the result, directs later reads to unresolved items, and flags conflicting readings. Compare the number of identified items to the actual number on the slide.
4. Repeat the question for just one corner. Verify that the selected region follows the question. A useful close-up may include nearby context. Inspect the requested coordinates and measured image sizes in the effort summary.
