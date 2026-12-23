# P5E - Model Center, Render Observatory, recovery and review

**Disposition:** `PASS_WITH_LIMITS`. The receipt (`P5E.json`) and the ledger are unchanged; this file records the follow-up of
2026-12-22 (branch `v5-p5e-workflow`, on top of `v5-p5d-motion`) and is not a new receipt.

## Faults found and fixed

- **A render that could not be signed failed only at its last step.** Without the `rfc8785` package, or with signing turned off, every frame was
  rendered and the file was then refused. Start, resume and the queue now refuse at once and say why (`publication_blocker`, `app/routes_output.py`), and
  `GET /api/provenance/receipt` answers with the reason instead of a 500.
- **Approved models were called missing.** The file check knew only the free-licence list, so models on this PC's own approval list showed as "missing".
  They are now verified against the approved size and hash and shown as "approved for this PC only". They are never downloaded or replaced by
  the repair, and `strict_free_ready` stays false.
- **The Models screen let you pick models that cannot run.** 26 of the 30 swappers in the list cannot run on this PC. They are marked "cannot run here" with
  the reason, and pressing one changes nothing.
- **The search icon lay over the text in every search box.**

## What was added

- **`GET /api/models/engines` covers every model family** (`app/roop/engine_inventory.py`): each choice, the files it loads, their state, licence position and hash.
  A choice the list cannot answer for is "not checked", never "ready". Clip2Seg is unavailable: its second network has no approved file.
- **Model Center:** your current setup first (each part, and output signing), the provider asked for, allowed and running, then every choice with its reason,
  with search and filters. "Refresh status" reads the engine's last check; it does not hash again, and nothing is downloaded from there.
- **The check before Start** warns about a selected model that cannot run and about signing.
- **Render Observatory** (Outputs, during a render): the engine's own four stages, counters, provider and elapsed time. All frames done reads "Frames done, finishing the
  file", not finished. A counter that makes no sense is shown as unknown.
- **Review** (Outputs, after a render): the frame ranges the engine left alone, with the reason; a press opens that frame in the Studio. "Save report" writes verdicts, counts,
  settings and model hashes, without file names, folders or pictures.
- **Check this file** (output viewer): hash, codec, size, length and sound read from the file itself, or "Unverified" with the reason.
- **Unfinished renders** are named on Outputs with the frame they can go on from. Opening one and resuming one ask in the page; resuming says that it uses the GPU.
- **Terminal:** search, and a copy that leaves out folders, file names and keys.

## Left out on purpose

- `identity_detail_strength`, `temporal_compositing_*` and `temporal_quality_*` have code that reads them but no control. They are off by default and no gain has been
  shown on real faces; the packet asks for a measured effect first.
- Installing models from the page. No model here has a licence that lets the app download it without asking.
- Ticking a review range as "seen", and a review list that survives an engine restart.

## Checks

`e2e/workflow.spec.js` (10 tests, demo engine), `app/tests/test_p5e_model_readiness.py` (10), and new cases in `render-model-center.mjs`, `render-review-desk.mjs` and
`render-recovery-desk.mjs` (now part of `test:render-checks`). On the real engine the Model Center and Models screens showed the true state of this PC's files.

| Check | Result |
|---|---|
| Lint, 375 render checks, build, `verify:offline`, generated types and controls | passed |
| Type check, 2.0 and demo server | passed. TypeScript was found in the shared `node_modules`; earlier stages reported it as not installed |
| Browser tests with the demo engine, every spec, final build | 163 passed, 0 failed |
| Full non-GPU backend suite | 10,031 passed, 73 skipped, 1 failed: WinError 145 on removing a temporary folder; the file passes alone |
| API parity, quality lock (`make_quality_lock.py --check`) | match |

Start-up download, gzip: 356,271 B (355,150 B before).

One independent read-only review (Haiku). It found that Clip2Seg and DMDNet could show ready without a network they need, that a failed answer about signing was
passed over, gaps in the redaction, a stale model list in the report, and a severity told by colour only. All are fixed; the first three have a test.

## UNVERIFIED / NOT RUN

- The observatory, the review ranges and the file check with a real render on the real engine. That needs a clip of someone who has agreed.
- "Ready" means installed, approved and the right size. The hash is checked by the integrity pass for required files and by the loader for the rest.
- `GPEN Realistic` with the developer switch `ROOP_GPENR_SIZE=256` loads a different file from the one listed.
- A bare file name with spaces in an old log line keeps its first words in a copied log, unless it is a clip that is loaded now.
- A screen reader, real touch.
