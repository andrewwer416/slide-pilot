# How to judge the pilot

Index the examples directory, then run the following questions individually. Keep this file out of the index. The two decks contain seven original synthetic slides. The arrows are intentionally different even though the labels repeat. For questions requiring two slides, turn off `SINGLE_IMAGE` and set `TOP_SLIDES` to 2.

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

Record a case in [scores.csv](scores.csv) for each real question. First use search, then pin the correct slide, then ask without pinning. Compare overview and detail on the same slide and question. For the difficult example preserve the original wording. Check each image in the report before rating.

1. If the slide is absent from the top ten, compare lexical search with Nemotron hybrid retrieval. Inspect OCR and the exported page. If both miss an unlabeled diagram, try the optional NIM image channel.
2. If the slide is found but omitted from the selected slides, the language model never saw it. Work on ranking.
3. If a manual box succeeds where the automatic one fails, work on region selection.
4. If the correct image is visible in a single-slide test and the answer is still wrong, check server image downscaling, then the model. Record the incorrect claim, including swaps of source and destination.
5. Count an answer as fully supported only if the conclusion and every necessary source are correct. Track unsupported claims and unnecessary refusals separately. Report elapsed time for retrieval and Inkling individually. A lower latency with worse evidence is not a quality gain.

## Measure retrieval separately from comprehension

Use a private CSV with the columns in this example. Use the actual filenames and slide numbers, leave slide numbers out of the questions and keep expected answers out of search text.

```csv
question,expected_deck,expected_slides
What does the S233 label point to?,routing.pptx,2
Which diagrams contain both Quartz and Archive?,flows.pptx,2|3
```

```sh
python3 package_model.py --evaluate dist/slide_pilot_demo.json --cases cases.csv
```

The command reports how many questions have **all** required slides in the first one, three and five results. It runs the keyword and identifier baseline entirely offline using SQLite FTS5. It never reads gateway credentials, calls either model or prints private questions. It does not measure Nemotron. For live hybrid ranking, send `Search: <question>` for each case, record the actual positions, then compare the top-three coverage with the offline results. If a package contains image vectors, the report shows the image rank separately from the text rank.

Test three stages independently. First, compare coverage on unpinned search. Second, score a pinned whole-slide read against the known answer. Third, score an unpinned High answer and verify that the cited evidence actually supports it. Include answerable lookalikes and questions with no answer. Track false answers alongside abstentions. Keep separate held-out decks for final evaluation.

A small regression check on the bundled synthetic decks used the 48 distinct station codes from the three routing slides. With the template `What does the S233 label point to?` and each code's hyphen removed, top-one keyword retrieval rose from 16/48 in 1.5.6 to 48/48 in 1.6.0. The original hyphenated form stayed at 48/48. This measures spelling normalization on a known fixture only. It gives no estimate of visual reasoning accuracy or the private corpus's embedding quality.

## Test model-directed zoom on unfamiliar material

Keep a set of unseen examples out of development. Include an editable PowerPoint, a flattened diagram, a dense table, a screenshot and a PDF page. Decide the correct answers in advance, including at least one question that the image cannot answer. Use only material approved for the package audience.

1. Use the `Inspect:` prefix. Pin the same slide, ask the same question in a new chat, and compare **AUTO_ZOOM** on and off. Repeat with the explicit `Zoom:` prefix. Keep temperature, model, rendering and question wording fixed.
2. Record the result, location of the evidence, actual regions in **Slide inspection details**, whether the model asked for them, latency and any unsupported claims. Score responses against the original files. A tool call alone earns no credit.
3. If a model skips a needed crop, repeat with an explicit request to use `zoom_slide`. If the correct region still fails, check that those details are visible in the stored render. Compare the same question without pinning to isolate retrieval failures.

The optional [handoffs.pptx](tests/handoffs.pptx) is a regression example only. Add it to a test package to check whether the model can follow overlapping strokes. The expected placements are Alder in Build, Birch in Design, Dahlia in Release and Elm in Review. Cedar ends at the divider between Build and Test. Keep this answer key outside the package.
