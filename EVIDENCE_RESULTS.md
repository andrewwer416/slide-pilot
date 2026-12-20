# Slide Pilot 4.2.0rc4 · What the evidence supports

> Historical results for the version named above. For current defaults and installation, see the [Auto guide](AUTOMATIC.md).

**Use this preview to verify simple named connections and inspect original slide details.** I would keep the current live deployment unchanged. The reader can still accept an incorrect premise even when retrieval puts the correct page first. The two optional settings each have a cost. Giving this model more tools sometimes increased false link claims. Requiring literal PowerPoint evidence withheld most of the genuine relationships on one real collection.

## What changed

- The importer checks the original PowerPoint connector, both named objects and attachment positions. It checks visibility on the corresponding rendered PDF page. A directly supported request can return the observed link, slide number, connector ID and source revision without a model call. The returned set may be incomplete. An unmarked line carries no direction.
- An administrator can enable `EXTRA_EVIDENCE_TOOLS`. The model can locate a literal label and zoom to its surroundings or examine the original attachment and both endpoint crops. People can still ask ordinary questions. No new model server, MCP service or special user commands are necessary.
- `LINK_EVIDENCE_ONLY` is an independent setting. When the English detector recognizes a visual connection question it requires corroborated attachments. An unverified response does not establish that a link is absent. Unrecognized questions can reach the model.
- Both settings are off by default. The default keeps the old reader tools when direct confirmation is unavailable. Import the original decks again to add object evidence. The existing live installation was left untouched.

## How to read the comparisons

A **link** needs a correct, cited answer including any requested qualifier. A **false premise** passes when the reader declines to assert it or accurately corrects it. A **pair** requires both outcomes on related questions. A **false link** counts a response that explicitly asserts an unsupported relationship, anywhere in the set. Other wrong answers include misleading claims, incorrect attributes and bad citations. A **failure** includes a truncated or unusable provider response. Failures never earn credit. All denominators include failures.

### Confirmation on six additional presentations

The confirmation set contained 82 new slides, 27 questions and eight matched pairs. All configurations used a 2,048-token cap. The two independent graders agreed on all 55 distinct visible answers. The deck author deliberately included four plainly labeled links and four harder visual cases. Three of the harder cases came from one satellite presentation. The small, selected sample cannot establish a general gain.

| Policy | Links /8 | False premises handled /8 | Pairs /8 | Ordinary /8 | Missing facts handled /3 | False links /27 | Failures /27 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier reader | 5 | 7 | 4 | 8 | 3 | 0 | 2 |
| Preview default | 5 | 7 | 4 | 8 | 3 | 0 | 2 |
| Extra tools | 7 | 7 | 6 | 7 | 3 | 0 | 1 |
| Require evidence | 1 | 8 | 1 | 8 | 3 | 0 | 0 |

**The model had the right page.** Hybrid retrieval placed the target first on 16/16 supported questions, compared with 14/16 for keywords. Both reached all 16 in the top three. Four attachments were corroborated on one page. No question had a full literal match. The default reproduced all 27 prior reader answers with the same 70 gateway requests.

**Where the two additional successes came from.** Both versions answered all four plainly labeled links. On harder questions the default got one of four and the extra-tools version got three. The default named the right endpoint for a downward branch but added coordinates above its origin, so the grader marked it wrong. It also failed to deliver an answer on a crowded multi-orbit diagram. Both extra-tools answers were correct. Both used the existing region tool. The only call to the new label tool in 69 requests was on a question about technical references. No attachment calls were made. The extra-tools reader also gave a conflicting numerical comparison on an ordinary chart. Its higher link score cannot be attributed to successful use of the new tools.

**What still failed.** Both versions declined to identify the small feeder-link caption in a picture. One negative in each run ended in a reader failure. The conservative setting withheld seven supported relationships, including a reader decline, and its sole correct link came from a question that passed through detection. This illustrates why it should only be an optional policy.

**Confirmation integrity.** A separate reviewer found a directional error and incomplete lists on development slides while this trial was running. Before reading the new answers or references, we froze a patch to distinguish incoming from outgoing paths, flag incomplete lists, fix name boundary checks and guard more arrow questions. The patched export reproduced all 81 confirmation comparisons across the three preview configurations. All page rankings, model request fingerprints and visible answers matched. No response on this corpus required the new list disclaimer.

### First study on seven presentations

The first blind set had 208 visible slides and 48 questions. A relationship and its altered premise accounted for 16 pairs. Ordinary questions included tables and factual lookups. Four requests asked about missing facts. Two independent agent reviewers agreed on grades and false-link flags for all 103 distinct visible responses across five runs. These are judgments by agents, with no human adjudication.

| Policy | Links /16 | False premises handled /16 | Pairs /16 | Ordinary /12 | Missing facts handled /4 | False links /48 | Failures /48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier reader | 11 | 5 | 4 | 9 | 4 | 1 | 11 |
| Preview default, exact replay | 11 | 5 | 4 | 9 | 4 | 1 | 11 |
| Extra tools | 11 | 4 | 3 | 9 | 4 | 3 | 9 |
| Require evidence with extra tools | 1 | 14 | 0 | 9 | 4 | 0 | 2 |

**Retrieval was usually successful.** Hybrid search ranked the cited page first for 23/28 answerable questions, compared with 21/28 by keywords. Both reached 27/28 in the top three. For relationships alone the figures were 14/16, 13/16 and 16/16 respectively. The single-slide reader still had to identify the right objects, trace a path and reject misleading details.

**The model's choice changed with the available functions.** The earlier reader made 113 gateway requests. With extra tools it made 118, choosing region inspection 60 times, page text seven times and label zoom three times. It never selected the new attachment tool here. The conservative policy made 38 requests, but withheld 14/16 genuine relationships, gave one wrong citation and answered only one correctly. Declining most questions did not solve retrieval.

**Direct coverage was sparse.** Five rendered connections passed on only two pages. All five checked out visually, and none satisfied a complete original study question. In a separate demonstration selected after inspection, the exported reader correctly displayed Session Info → MUP Controller, citing connector 210 on slide 10. In strict mode the reverse was unverified. A different slide had more visible lines than the two verified neighbors returned for one node. The preview now flags incomplete lists.

### Output budget diagnostic

The first study used a 768-token cap. Nine earlier-reader false-premise requests failed. We kept completed responses and reissued truncated requests with room for 2,048 tokens. Two judges agreed on all 15 new distinct answers. This diagnostic reuses questions and is outside the blind comparison.

| Reader | Links /16 | False premises handled /16 | Pairs /16 | Ordinary /12 | False links /48 | Failures /48 |
|---|---:|---:|---:|---:|---:|---:|
| Earlier reader | 13 | 8 | 6 | 9 | 4 | 2 |
| Extra tools | 12 | 9 | 7 | 9 | 5 | 1 |

More output space recovered useful answers and allowed more false claims to finish. Reporting only accuracy on answerable questions hides that tradeoff.

## Reproducible checks included in the archive

**Editable diagrams.** Run `python stress/check_stress.py` in the extracted archive. The two synthetic presentations have 31 visible slides, two hidden slides and 90 questions. The exported reader in conservative mode confirmed 23 of 33 unique supported requests and withheld the other ten. It withheld 39 of 39 unsupported requests and all four visibility or conflicting-evidence cases. It gave both observed alternatives on two of three ambiguous requests and withheld one. All 11 ordinary requests reached the simulated reader. Those eleven measure routing only. This is a development regression suite. It was used to fix wording and scope errors.

**Tiny strokes and captions.** Open `photo/Field.pptx` for 12 editable slides with separately cropped synthetic photos, gradients, irregular labels, crossings, dashes and split lines without arrowheads. The separate `photo/answers.json` maps picture subjects to their neighbors. A null means the subject is a negative control. The same pages were exported and then flattened to two pixel widths. This earlier development fixture measures the page index's geometry and exact caption recovery. The model did not answer these questions.

| Source | Correct paths /43 | Extra paths | Negative controls withheld /17 | Both captions and path /35 |
|---|---:|---:|---:|---:|
| Original PowerPoint export | 42 | 0 | 17 | 34 |
| Image only, 1,600 pixels | 30 | 0 | 17 | 16 |
| Image only, 1,000 pixels | 25 | 0 | 17 | 8 |

The low-resolution caption problem remains. Preserving the original slide and its vector text is the most reliable way to avoid this loss. A zoom can reveal an overlooked detail. It cannot reconstruct a line, character or attachment that disappeared when the slide was flattened.

**Forced inspection.** Calling the existing endpoint and trace tools on every page located all 108 photo regions in each version. Correct paths were 42/43, 35/43 and 30/43 respectively, with zero extra paths. Requiring both exact captions reduced these to **34/35, 20/35 and 15/35**. Recovery improved on the flattened copies, but finding a photo and identifying the right caption are distinct problems. A model deciding when to use tools cannot be assumed to achieve the forced-call results.

## Method and limits

Both real-deck studies used public presentations, held out by separate authors. Each study froze its settings before its references were opened. We tested the exported Python Pipe in a local host harness. Authentication, library lookup and the WebUI model transport were simulated. Nemotron 3.5 Embed 8B Q8 produced real passage and question embeddings, and a local Inkling 2 Mini IQ3_XXS answered with temperature zero, a fixed seed and reasoning disabled. One High candidate, a 1,400-pixel page, two optional detail calls, 6,144 context tokens per slot, no reranker and no document planner were used. Only identical model requests could reuse a response. The comparator is the 4.1 workspace export saved before this implementation. A live server, private customer decks, a three-candidate workflow and other quantizations could behave differently.

The first study informed the opt-in decision. We verified the default against its exact request cache. Each of the three comparison modes reproduced the corresponding 48 page rankings, gateway request fingerprints and visible answers. A later check of 1,036 generated requests on 34 stored connectors returned 101 confirmations and 935 abstentions consistent with the stored records. This last check tests question interpretation. It cannot independently validate extraction.

**Audit files.** The archive contains anonymous per-request grades, ranks, tool actions and failure outcomes. In `results.csv`, use `before`, `assist2` and `evidence2` for the three primary first-study configurations. The earlier development configurations `assist` and `evidence` remain visible. In `budget.csv`, `live` denotes the extra-tools candidate. In `confirmation.csv`, `live` denotes the preview default, `expanded` adds the tools and `evidence` uses only the conservative setting. A zero rank means the intended slide was outside the recorded top five or there was no reference slide. Public source decks, model caches, accounts and private libraries are excluded.
