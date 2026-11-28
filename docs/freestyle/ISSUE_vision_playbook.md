TITLE: Vision pipeline playbook: what the clean-room Vision Intern project found, and how to build it into Freestyle Inventory

> **Read this first — clean-room notice.** This issue was written from a *separate* repository
> (`dbirks/vision-intern-freestyle-inventory`, branch `freestyle-cartridges`). We have **not** read the
> Freestyle Inventory codebase, so every statement about "your current code" is a **question or an
> assumption**, never a claim: those are marked `A?` and collected in §10. Every number here is copied from a
> document or a run artifact in *our* repo, with the source named next to it.

---

## 1. Summary

We built and evaluated an end-to-end cartridge-counting pipeline for the Freestyle cabinet — raw photos to
per-SKU counts — with human-verified ground truth and a frozen, checksum-verified inference bundle. Inference
is CPU for the detector plus one vision-language-model call per cartridge; all GPU training ran as Kubernetes
Jobs on the home cluster.

**Where everything lives** (public fork, branch `freestyle-cartridges`):

| What | Path |
|---|---|
| Final report: exec summary, results, limitations, **correction history** | `docs/freestyle/REPORT.md` |
| Human-GT tables (generated) + machine-readable twin | `docs/freestyle/RESULTS_GT.md`, `docs/freestyle/results_gt.json` |
| Reader bake-off · GT protocol · phone quiz · failure catalogue · cost ledger | `docs/freestyle/READER_COMPARE.md`, `GT_PROTOCOL.md`, `QUIZ_APP.md`, `FAILURES.md`, `RESOURCES.md` |
| Contract we worked to · how to run the CLI · endpoint findings · upstream reuse map | `docs/freestyle/ARCHITECTURE.md`, `HOW_TO_RUN.md`, `llm_collective.md`, `VISION_INTERN_MAP.md` |
| Pipeline / detector / reader / counting code | `freestyle/pipeline.py`, `freestyle/infer/detector.py`, `freestyle/vlm_identify.py`, `freestyle/count/` |
| k8s plumbing · re-score-everything script | `k8s/` (`submit.sh`, `collect.sh`, `stage-data.sh`, `job-template.yaml`) · `scripts/finalize_after_gt.sh` |
| Site/UX sister issue (already posted) | **#30** — this issue deliberately does **not** repeat its UI content |

**Headline result (human ground truth).** The selected architecture — a tiled **RF-DETR Small** detector
trained on cartridge **front faces** (`G2_rfdetr_small_faces`) plus a **Qwen 3.8 Flash Next** two-stage reader
(`vlm_flash`) — on the **3** test photos a human could actually count (human totals **22, 25, 28** cartridges):

| Metric | Value (95 % CI) | Read from |
|---|---|---|
| Total count MAE per photo | **1.000** [0.000, 2.000] — per photo **0**, **1**, **2** cartridges | `RESULTS_GT.md`, row `G2_rfdetr_small_faces-7c7b4587 \| vlm_flash \| off \| all` |
| Top-shelf count MAE | **0.667** [0.000, 1.000] | same |
| Bottom-shelf count MAE | **1.000** [0.000, 2.000] | same |
| Identity accuracy (reader names the product on boxes a human also named, IoU ≥ 0.5) | **0.759** [0.714, 1.000] — **22 / 29** crops | same |
| Alternative reader (Inkling 2 Mini) on the same boxes | 0.655 [0.571, 1.000] — 19 / 29 | same |
| AP50 vs human-filtered **whole-cartridge** boxes | **0.527** (whole-box detectors: `S2` 0.950, `C1` 0.983) | same + `REPORT.md` §8.2.4 |
| Exact per-SKU inventory rate | **0.000** on **1** image — do not quote | same |

> [!WARNING]
> **n = 3 photographs of one cabinet, one stocking arrangement** — three door-openings (captured 2026-09-11,
> 2026-09-19, 2026-10-08) from the only stocked arrangement in the corpus (`REPORT.md` §1.1, §2.4). 9 of the 12
> test photos were answered *"not a usable cabinet view"* and are **excluded, never zeroed**; every threshold
> was chosen on **one** usable validation photo. At n = 3 a bootstrap interval is arithmetic, not evidence — the
> runner-up's interval [1.000, 3.000] starts exactly at the winner's point estimate (`REPORT.md` §11.1–11.2).
> Treat this as a **playbook that works**, not a benchmark to quote to customers.

**The most valuable finding is not a model result** — it is that **the photo is the ceiling**: only **54 of
1,383** declared frames survived retention; only **21 of 40** usable cabinet frames reach our "sharp" bar
(Laplacian variance ≥ 20, and the sharpest frame in the corpus scores **26.1**); and a human could not count
**9 of 12** held-out photos. A fixed camera, sharpest-frame selection and honest "not usable" semantics move
that number more than any detector swap (#30 makes the same point from the product side).

---

## 2. What Vision Intern is, and which parts we used

Vision Intern (upstream in the same repo: `workflows/`, `tools/`) is a VLM labelling → VLM-as-judge → RF-DETR
training stack with an agent-facing tool registry. We used it as the **data factory** and replaced everything
downstream that assumed Hugging Face Jobs/Hub. Full map with `path:line` citations:
`docs/freestyle/VISION_INTERN_MAP.md`.

| Vision Intern piece | What we used it for | What we extended / replaced |
|---|---|---|
| `workflows/vlm_label.py` (`label_dataset`) | Pseudo-label cabinet frames: full-frame + tiled calls, one `cartridge` super-class | Dense-scene knobs we added upstream: `max_dimension=None` (no downscale), `image_format="png"`, `jpeg_quality`, `tile`, `tile_overlap`, `max_tokens`, edge-box rejection, `finish_reason=="length"` → depth-1 quadrant auto-split, `label_aliases`, `keep_unmatched`, `recursive`, `image_paths` (commits `fb8c805`, `289cc0e`, `4b96e5f`) |
| `workflows/vlm_judge.py` (`judge_labels`) | Verify proposals via **crop-judge mode** (numbered padded crops) rather than full-frame overlays | `judge_mode="crops"` + `judge_batch_size` (we pass 8) and explicit `max_tokens=4096` (upstream default is **1024 unless the model name contains `lfm3-vl`** — a trap); tolerant verdict parsing; `unjudged` instead of a fake `incorrect` |
| `tools/vlm_detect.py` / `tools/vlm_client.py` | Box parsing + transport to the LLM Collective | `VLMResponse` (`str` subclass carrying `finish_reason` + `usage`), real `temperature`/`top_p`/`seed`/`extra_body`, `raw_response_log` JSONL audit. It **still** defaults to 1280 px JPEG q85 and same-label-only `nms`, so every caller passes knobs explicitly |
| `tools/bbox_utils.py` | IoU / containment / NMS primitives | Class-agnostic NMS, containment suppression, weighted box fusion across tiles and runs → `freestyle/geometry.py` |
| `workflows/gen_descriptions.py` | One physical-object definition per catalog label (the human-approval gate) | Used as-is against the Collective; it probes a blank generated image, so no private pixels leave the machine |
| `workflows/train_rfdetr.py` | — (**not used**) | Hardcodes `rf-detr-large` at **704×704**, **drops zero-box frames**, defaults `HorizontalFlip` + `HueSaturationValue` (breaks shelf-side and brand-colour identity), pushes to Hub. We call `rfdetr` / `ultralytics` directly (`freestyle/train/train_detector.py`) with an explicit `resolution`, masked shelf tiles and no-flip/no-hue augmentation |
| `jobs/*` (HF Jobs) and its eval scripts (`eval_vs_gt.py`, `eval_pr_roc.py`) | — (**not used**) | Replaced by `k8s/` Jobs + `freestyle/experiments/{schema,launch,entry}.py` (nothing is pushed to a Hub), and by `freestyle/eval/` (`matching.py`, `metrics.py`, `evaluate.py`, `failures.py`, `score_all.py`) — nothing upstream computes ID top-1, count MAE, exact-inventory or bootstrapped CIs |
| (all ours, built on top) | — | Two-stage crop identifier `freestyle/vlm_identify.py`; shelf fit + duplicate suppression + pair rule `freestyle/count/`; frozen bundles `freestyle/artifacts.py`; CLI `freestyle.cli count\|fuse\|bundles`; phone quiz `freestyle/quiz/`; Collective client `freestyle/collective.py` |

The agent instruction file `.claude/agents/freestyle-cartridge-runner.md` encodes the two-phase discipline we
followed: **phase 1** audit → splits → bootstrap labels → **halt at the human-GT gate**; **phase 2** only once
human GT exists: train → eval → export bundle → CLI demo, with clean-room, private-data, GPU-only-on-cluster,
Collective-only-VLM, val-only-threshold and train-only-gallery invariants enforced.

---

## 3. Selected architecture, step by step

Everything below is the shipped bundle `artifacts/rfdetr-faces-final` (its `pipeline.yaml`, `manifest.json` and
`classes.json`; see `HOW_TO_RUN.md` §5). Values are the literal YAML/JSON values.

```
      photo (original pixels, never re-encoded)
                    │
                    ▼
  [1] TILE          1024 px tiles, 0.25 overlap   (freestyle/geometry.py:make_tiles)
                    │  each tile cropped from ORIGINAL pixels
                    ▼
  [2] DETECT        RF-DETR Small, single class "cartridge" (front faces)
                    │  per-tile floor score_thr 0.3 (TiledDetector default; the bundle
                    │  ships no localizer score_thr) → boxes back in original px
                    ▼
  [3] TILE MERGE    same-class NMS @ IoU 0.5 (merge_tiled; one class ⇒ de-facto
    │               class-agnostic)  → keep rows with score >= score_thr 0.65
                    ▼
  [4] SHELF FIT     assign_shelves(..., max_rows=2): union-find stack collapse,
    │               BIC-selected quadratic row bands, tier + column per box
    ▼
  [5] DEDUP         suppress_duplicates: IoU 0.45 | containment 0.70 |
    │               same-row IoU 0.30 when x-overlap >= 0.50 of the narrower box
    ▼
  [6] SHELF HINT    per-box top/bottom hint from the fitted rows
    │
    ▼
  [7] IDENTIFY      one Collective call per crop (≤ 2 in-flight):
    │               stage 1 brand family (crop upscaled 2×)
    │               stage 2 part numeral (bottom-half region upscaled 3×) → 1 / 2 / "unreadable"
    ▼
  [8] ID GATE       id_score < identity_thr 0.45 → class = "unknown"  (never guessed)
    │
    ▼
  [9] COUNT         aggregate_counts per SKU + unknown; flags: gap / overlap /
    │               neighbour_vote(report) / pair_rule(report)
    ▼
  [10] OUTPUT       {counts, unknown, flags, timings_ms, overlay, detections[]}
```

1. **Tiling** — `tile: 1024`, `overlap: 0.25` (`pipeline.yaml → localizer`); tiles are cut from the original
   file and every annotation/box/crop stays in **original image pixel coordinates**. Tile size was the biggest
   detector lever: same Medium weights and epochs at tile 768 → 1024 → 1280 gave model-label AP50 0.614 → 0.697
   → **0.710** and count MAE 6.000 → 4.417 → **3.583** (`REPORT.md` §8.1, §8.3) — bigger tiles keep shelf context
   and cut fewer objects in half at a seam.
2. **Detector** — `RFDETRSmall`, class-agnostic single class `cartridge`, `resolution: 576` per the config and
   the run's `meta.json` (`configs/experiments/G2_rfdetr_small_faces.yaml`; note `REPORT.md` §1.1 prose says
   "512 px", which is `C1`'s value — trust the config). Trained on **9 train frames / 597 front-face model
   labels**, 100 epochs, batch 8, early stopping patience 15, seed 42. Boxes out: xyxy + `score`.
3. **Threshold** — `score_thr: 0.65`, chosen by minimising **validation** counting error on the **one** usable
   val photo (`threshold_source: val` on all 184 rows of `results_gt.json`). Two floors exist: the detector's
   per-tile floor (default 0.3; the bundle sets no `localizer.score_thr`) and `counting.score_thr`. A bundle
   export must restate the val-selected value or it inherits the run's own (`0.5587` for `G2`, and `0.308` for
   the alternative bundle instead of its own `0.20`).
4. **Shelf fit** — `assign_shelves`: two-high stacks are union-found into one *column* with `tier` indices, then
   up to `max_rows` quadratic y-bottom curves are extracted robustly and compared by **BIC**; boxes also get a
   left→right `column_idx`. `max_rows: 2` is load-bearing — with 4 the two-high NNS stack becomes a phantom third
   shelf.
5. **Duplicate suppression** — class-agnostic, after tile merge: `suppress_iou 0.45` and
   `suppress_containment 0.70` (intersection ÷ smaller area, so a seam sliver never survives beside the full
   box), plus a looser `suppress_row_iou 0.30` when two same-row boxes overlap in x by ≥ `0.50` of the narrower
   one. Val-only tuning; on val vs bootstrap labels it took overlapping pairs **13 → 0** (§8.5).
6. **Reader** — `identifier: {type: vlm_crop, model: qwen3-8-flash-next, mode: two_stage, upscale: 2}`, i.e.
   `freestyle/vlm_identify.py:VLMCropIdentifier` (`CropIdentifier`):
   - **Stage 1 (family):** the 2× Lanczos crop + catalog descriptions + per-family visual cues (`FAMILY_CUES`),
     returning `{family, confidence}` with *"Do not guess the part number."* With `shelf_hint: true` the per-box
     hint is appended (`Caller-provided shelf: top. Use this as a hint.`) — that hint is what stopped the
     red/silver bottom shelf being answered as top-shelf `hi-c` (§10.1).
   - **Stage 2 (part numeral):** two-part families only (Coca-Cola, Diet Coke, Dr Pepper, Coca-Cola Zero); crops
     `part_region = (0.0, 0.5, 1.0, 1.0)` and upscales **3×**, asking strictly for `1`, `2` or `"unreadable"`,
     *"Do not guess."* **Thinking budget / concurrency:** at `max_tokens ≤ 64` this model spends the whole budget
     on thinking tokens and returns empty text (`finish_reason=length`) — use **≥ 256**; this path uses the client
     default **4096** (labelling and the bake-off used **8192**). `identify_batch` is a
     `ThreadPoolExecutor(max_workers=2)`: **≤ 2 in-flight requests per process**. (`llm_collective.md`,
     `READER_COMPARE.md`)
7. **Box coordinate convention** — any VLM that returns *boxes* (our grounding path `freestyle/vlm_ground.py`) is
   prompted **and parsed** on the **0–1000 normalised grid** (`coord_mode='norm1000'`) per tile/region, then
   denormalised to original pixels. Measured: Flash Next **ignores pixel-coordinate prompts and always returns
   0–1000**, Inkling obeys whichever convention it is asked for, and `max_side` is a request-size knob only — no
   model rescales its boxes to the sent size. Normalised is therefore the only safe universal parse
   (`llm_collective.md`, "Coordinate conventions").
8. **Identity gate** — `identity_thr: 0.45`; below it (or for a bare generic `cartridge`) the box lands in
   `unknown`, never guessed into a SKU. Deviation: the *scored* rows used `0.25`, so the live demo is more
   `unknown`-heavy than the 0.759 identity number (§8.9 deviation 1).
9. **Counting + flags** — `aggregate_counts` builds the per-SKU vector; `suspicious_gaps` (edge gap > 1.6× median
   box width) and `suspicious_overlaps` (in-row IoU ≥ 0.5) raise `gap`/`overlap`; `neighbour_vote: report`
   suggests a class from confident neighbours without applying it; `pair_rule: report` runs `infer_pairs`
   (Part-1/2 alternation along a shelf, anchored on any legible numeral, flags `odd_run` /
   `conflicting_anchors`) without changing any class.
10. **Burst fusion** (separate command) — frames of **one door opening** must never be summed;
    `freestyle.cli fuse` combines per-frame count vectors with `max` (default) / `median` / `weighted_mode`
    (`--weights`). Caveat: `max` amplifies whichever frame the detector liked best, and fusion has never been
    scored against human answers.

**Output JSON shape** — the contract worth reusing (`freestyle.cli count --json --out DIR`; from
`runs/cli_faces_demo/counts.json`):

```json
{
  "bundle": "rfdetr-faces-final",
  "device": "cpu",
  "images": [
    {
      "image": "…/local/downloads/frame.jpg",
      "counts": {"NNS": 6, "Hi-C": 5, "Ingredient Solution AA": 1, "Dr Pepper Part 2": 1,
                 "Fanta": 2, "Ingredient Solution CC": 2, "Lemon Flavor": 1, "Sprite": 1},
      "unknown": 7,
      "flags": [],
      "timings_ms": {"localize": 1783.9, "deduplicate": 616.3, "identify": 64901.3, "count": 5.2},
      "overlay": "runs/cli_faces_demo/frame.png"
    }
  ]
}
```

`counts` keys are catalog **display names**; `unknown` is the *counted-but-not-named* bucket and is **not**
inside `counts`. In-process (`freestyle/pipeline.py:Pipeline.run`) the result additionally carries `detections`
(`box` xyxy in original px, `score`, `class`, `id_score`, `family`, `part`, `shelf`, `column`,
`proposed_class`/`proposed_score`), `duplicates_removed` and `rows`. Flag objects are
`{"type": "gap"|"overlap", "detections": [i, j]}`,
`{"type": "neighbour_vote", "detection": i, "suggested_class": …, "suggested_score": …}` and
`{"type": "pair_rule", "detection": i, "run_id": …, "flags": ["odd_run"], "suggested_class": …}`.

**Why the front face is the detection target** (`REPORT.md` §8.7, §8.2.4). Under the fisheye the bottom row leans
outward, so a whole-cartridge box covers parts of its neighbours; the narrow printed **face** (logo + Part
numeral) is small, upright and non-overlapping — mean neighbour max-IoU **0.119** vs **0.201** — and the
labeller read **59** Part numerals off 597 faces where whole-box crops yielded **2 of 123**. The trade-off:
against whole-cartridge human boxes faces score AP50 **0.527** vs `S2` **0.950** / `C1` **0.983**, because a face
*is* a fragment of a cartridge box by construction. Pick by need: a **count** (faces) or **boxes** (whole
cartridge).

---

## 4. Evidence

All human-GT rows are scored on the **same 3 usable test photos**: 184 (localizer × reader × pair) rows, printed
as 552 lines once split by the 3 subsets, plus per-class rows; 57 run/identifier combinations were skipped with
a recorded reason (31 `missing val or test predictions`, 26 `insufficient val crops`). One command produces them:
`scripts/finalize_after_gt.sh --skip-quiz` (`REPORT.md` §3, §8.2, §8.9; `freestyle/experiments/score_all.py`).

**4.1 Counting — every collected localizer, same 3 photos, Flash Next reader, `pair=off`** (`REPORT.md` §8.2.1)

| Localizer (val-selected `score_thr`) | Total MAE (95 % CI) | Top | Bottom | Identity (matched crops) | AP50 vs human whole-cartridge boxes |
|---|---|---:|---:|---|---:|
| **`G2_rfdetr_small_faces` (0.65) ← selected** | **1.000** [0.000, 2.000] | **0.667** | **1.000** | **0.759** (22/29) | 0.527 |
| `S2_c2_tile1280` (0.20) ← alternative | 2.000 [1.000, 3.000] | 1.000 | 1.000 | 0.590 (23/39) | **0.950** |
| `S7_c2_tile1280_copypaste` (0.65) | 3.000 [3.000, 3.000] | 1.000 | 2.000 | 0.590 (23/39) | 0.964 |
| `S1_c2_tile768` (0.75) | 3.333 [0.000, 8.000] | 3.667 | 1.667 | 0.590 (23/39) | 0.925 |
| `C1_rfdetr_small_agnostic` (0.85) | 3.667 [2.000, 6.000] | 1.667 | 2.667 | 0.590 (23/39) | **0.983** |
| `D1_rfdetr_small_multiclass` (0.70) | 3.667 [2.000, 7.000] | 2.333 | 1.333 | 0.622 (23/37) | 0.894 |
| `G1_rfdetr_medium_faces` (0.45) | 3.667 [3.000, 5.000] | 1.000 | 2.667 | 0.750 (21/28) | 0.561 |
| `S3_c2_copypaste` (0.85) | 3.667 [0.000, 6.000] | 2.000 | 3.000 | 0.622 (23/37) | 0.964 |
| `B1_owlv2_dinov2` (zero-shot, 0.05) | 4.000 [1.000, 8.000] | 6.000 | 8.000 | 0.640 (16/25) | 0.507 |
| `S5_rfdetr_large_agnostic` (0.85) | 4.333 [0.000, 8.000] | 1.667 | 4.000 | 0.639 (23/36) | 0.970 |
| `C2_rfdetr_medium_agnostic` (0.90) | 8.000 [5.000, 14.000] | 3.000 | 5.000 | 0.636 (21/33) | 0.889 |
| `B3_gdino_dinov2` (zero-shot, 0.10) | 13.000 [5.000, 19.000] | 8.667 | 4.333 | 0.708 (17/24) | 0.522 |
| `S6_owlv2_containment` (zero-shot, 0.05) | 14.000 [11.000, 18.000] | 9.000 | 5.000 | 0.750 (9/12) | 0.357 |

What that says: trained tiled detectors beat **zero-shot open-vocabulary by 4–14× on count MAE** (zero-shot
models merge adjacent cartridges and whole 2-high stacks — `FN:adjacent_merge` 51 in `B1`, 45 in `B3`); putting
the 18 SKUs inside the detector head (`D1`) was **worse** than detecting generically and reading the crop (its
own head names 16/37 = 0.432 where the VLM reader on the same boxes gets 23/37 = 0.622); copy-paste augmentation
bought box quality, not count accuracy; and the *same* face labels scored 3.667 with a Medium detector (`G1`) vs
1.000 with the Small one (`G2`) — so "faces count better" is **not** established as a family property, only
"this checkpoint at this threshold counted best".

**4.2 Reader bake-off** — 44 answered test crops (39 with a definite human identity), prompts identical to
production, no prompt tuned on those crops (`READER_COMPARE.md`):

| Reader | Mode | Top-1 vs human (Wilson 95 %) | Family correct | Part numeral correct | Abstain `unknown` | s/crop |
|---|---|---|---|---|---|---|
| Flash Next | `two_stage_shelf` (shipped) | **0.56** [0.41–0.71] | **0.69** | **0.09** (1/11) · readable 9 % | **18 %** | 9.1 |
| Flash Next | `two_stage` | 0.51 [0.36–0.66] | 0.56 | 0.00 | 21 % | 8.9 |
| Flash Next | `single` | 0.18 [0.09–0.33] | 0.18 | 0.00 | 72 % | 11.5 |
| Flash Next | `contact_sheet` | 0.21 [0.11–0.36] | 0.21 | 0.00 | 59 % | 9.6 |
| Inkling 2 Mini | `two_stage_shelf` | 0.49 [0.34–0.64] | 0.67 | 0.00 (0/11) | 44 % | **3.5** |
| Inkling 2 Mini | `two_stage` | 0.46 [0.32–0.61] | 0.54 | 0.00 | 38 % | 3.5 |
| Inkling 2 Mini | `single` | 0.21 [0.11–0.36] | 0.21 | 0.00 | 77 % | 6.5 |
| Inkling 2 Mini | `contact_sheet` | 0.00 [0.00–0.09] | 0.00 | 0.00 | 100 % | 4.6 |

Inside the corrected scoring, Flash Next beats Inkling on **all 13** localizers where both readers are defined,
and the margin is largest on face crops (0.759 vs 0.655 on `G2`); the embedding-kNN identifier collapses to 0.034
(1/29) there — **face embeddings do not transfer**, so a face detector must be paired with a reading VLM, not a
gallery. The Wilson intervals overlap on n = 39, so the 0.08 point gap is directional; the durable signals are
*two-stage + shelf hint ≫ single-shot ≫ contact sheet* and *abstention 18 % vs 44 %*.

**4.3 Per photo, selected run vs the alternative** (`REPORT.md` §8.2.1 signed-error table, rows ≥ each run's own
`score_thr`, scored path):

| Localizer | thr | `002.jpg` (human 22) | `065.jpg` (human 25) | `045.jpg` (human 28) | Total MAE |
|---|---:|---:|---:|---:|---:|
| **`G2` faces** | 0.65 | **22 (0)** | 23 (−2) | 27 (−1) | **1.000** |
| `S2` whole cartridge | 0.20 | 25 (+3) | 23 (−2) | 29 (+1) | 2.000 |

**4.4 Live bundle vs scored row (the suppression gap — read before quoting 1.000).** `score_all` counts saved
prediction rows above `score_thr`; the CLI additionally applies duplicate suppression and the 2-shelf refit. Same
weights, same threshold, different totals (`REPORT.md` §7.4):

| Frame | Rows ≥ 0.65 (scored) | Live bundle boxes | Human | Scored error | Live error |
|---|---:|---:|---:|---:|---:|
| `local/downloads/frame.jpg` (val) | 27 | **26** | 26 | 1 | **0** |
| `e194690f…/002.jpg` | 22 | **21** | 22 | **0** | 1 |
| `581c0d5e…/045.jpg` | 27 | **25** | 28 | 1 | **3** |
| `3270fb41…/065.jpg` | 23 | **never run live** | 25 | 2 | — |

Mean live error on the two frames where the live bundle has been measured: **2.0** vs **0.5** scored. The
suppression knobs were tuned on model-label val overlap, not against these photos. **Re-tune them (or score with
them) before any live number is published.**

**4.5 Phone-photo reference check — NOT scored, NOT evidence.** Two sharp photos taken by hand at the open
cabinet, deliberately outside the frozen split: never trained on, never in the gallery, never in test scores.
`rfdetr-faces-final` boxed **26** and **24** cartridges (1 and 6 left `unknown`); the whole-cartridge
`rfdetr-final-v2` bundle boxed only **25** and **18** on the same two photos (`runs/phone_rfdetr-*.json`,
`devlog/content/2026-11-28-phone-first-look.md`). Naming stayed the weak link even on crisp photos (it reported 3
Fanta where 2 faces are visible) and was slow — the dev log says ~**7–8 minutes per photo** because the Collective
was at capacity and every call kept retrying (`timings_ms.identify` = `404320.1` and `464083.4` for the faces
bundle's two photos, `1005939.86` for the whole-cartridge bundle's first). No human counts exist for these two
photos yet, so 26/24 is an observation, not an accuracy claim — but it does support "the camera is the
bottleneck".

**4.6 Timing and resources** (`RESOURCES.md`, `HOW_TO_RUN.md` §6).

| What | Measured |
|---|---|
| Detector on GPU (k8s Job, RTX 5090) | `G2` test **0.242 s/img**, val 0.365 s/img, train 191.4 s, job wall 262 s, peak 6.89 GiB. (`S2`: 0.223 / 0.309 s/img, 145.2 s train, 213 s wall, 4.09 GiB) |
| Detector on CPU (this host) | localize **1.71–1.78 s/photo** + dedup 0.49–0.62 s |
| Reader | **3.0 s/crop** on the demo run (72 crops); **9.1 s mean / 6.3 s median** in the bake-off → plan **3–9 s per cartridge**, i.e. **75–225 s per stocked photo** (~25 cartridges) |
| Where the time goes | 3-frame demo: localize 5.24 s, dedup 1.72 s, count 0.013 s, **identify 216.13 s** of a 230.54 s wall = **~94 %** of pipeline stage time |
| Process cost, CPU | **1.26 GB peak RSS**, 230.54 s wall, exit 0 (`runs/cli_faces_demo/wall.json`); the older kNN bundle peaked at 1.73 GB |
| Whole-project API budget | ~1,149 Collective calls / ~110 min wall for labelling + judging + identifying, **0 failed calls**, ≤ 2 in-flight, 600 s retry budget per call. Reader bake-off 359 calls; Flash re-pass 362 (315 family + 47 part, 54 cache hits), 0 failed |
| GPU card time burned | window #1 ≈ **61 min** across 12 jobs (~25 min of it unpack+pip); window #2 **401 s** for 2 jobs — closed after ~12 of the ~60 minutes offered because more variants could not separate the two label spaces |

Operational conclusion: **the reader, not the detector, is the bottleneck.** A local reader (embedding gallery) was
measurably worse against a human — 0.436 on whole-box crops, 0.034 on face crops — so latency is the price of
naming quality, and the site must stream counts in rather than block (see #30).

---

## 5. Ground truth and evaluation protocol (trustworthy numbers, little human effort)

Model labels are **never** ground truth; everything human-verified lives under `data/gt/` only
(`ARCHITECTURE.md`, `GT_PROTOCOL.md`). The sequence that worked:

1. **Bootstrap proposals with VLMs, cheaply.** `freestyle/bootstrap_labels.py` = `label_dataset` (Inkling,
   full-frame **and** 1280 px tiles, `max_dimension=None`, `image_format="png"`, `max_tokens=8192`) → **weighted
   box fusion** across the two runs (`fusion_iou 0.55`, which is also how a `score` is produced — single-shot VLM
   detection emits none) → `judge_labels` in **crops mode** (`qwen3-8-flash-next`, `judge_batch_size 8`,
   `max_tokens 4096`) → two-stage crop identity. It produced **563 proposals over 29 unique cabinet scenes** and
   cut `unknown` labels from **77.8 % (438/563)** to **45.5 % (256/563)**, for 266 + 686 calls and 0 failures.
   **The judge can only delete, never add** — recall is set by labelling.
2. **Freeze splits by group, never by frame.** `freestyle/make_splits.py`: the unit is the **door opening**
   (server event uuid; the 12-frame burst is one group). 69 images / **56 groups** → train 11/22, val 6/6, test
   11/12 (a deliberately hard 40 % slice), exclude 28/29 (`no_cabinet` + `occluded`).
   `data/splits.frozen.json` is authoritative and `--check` verifies **0 near-duplicates touching `test`** at
   pHash Hamming ≤ 8; two cross-opening pairs do cross train/val (Hamming 2 and 3, both upside-down) — recorded,
   not hidden.
3. **Ask a human the cheapest high-information question: the phone quiz.** `freestyle/quiz/` (`QUIZ_APP.md`) — you
   never draw a box. Per image: one **count** question on a numbered ≤1280 px overlay (*"Model counts N top / M
   bottom (T total). Correct?"* → ✓ / fix with two steppers / **not a usable cabinet view** / skip), then one
   **crop** question per proposed box (original pixels, 15 % padding, up to 6× upscale, context thumbnail, model
   guess + confidence, big tap targets: 18 catalog chips with colour swatches, plus "Can't tell (unknown)",
   "Not a cartridge", "Box covers 2+ cartridges", "Box cuts a cartridge (partial)", and on two-part guesses
   "Part 1 / Part 2 / Can't tell". Answers are append-only JSONL with `fsync` — resumable and undoable.
   **~20 minutes of tapping produced the whole human GT pass.**
4. **Spend the human budget on uncertainty, not coverage.** `freestyle.quiz.active` re-prioritises the queue into
   three purposes and never drops an already-answered question: `eval` (test — measurement only, never read by any
   gallery), `tune` (val crops where the current identifier is unsure, `conf_thr 0.6`), `train` (gallery picks:
   two-part families the reader could not resolve, then classes with fewer than `MIN_GALLERY` examples). That cut
   the queue from **333 questions / 18 images** to **180 / 28 images** (12 test eval + 6 val tune + 10 train
   gallery). Final tally: **186 records / 180 distinct `qid`s** answered. But *answered* ≠ *informative*: 32 of 60
   train answers were a deliberate "can't tell" and 17 rejected the box geometry, leaving **11** usable human
   identity labels; of the 40 val crop answers, 39 sat on frames marked *not usable* and the 40th was a `two_plus`
   box whose class is `unknown`, so every `+val` identity gallery is empty (`val_gallery_size: 0` on all 184 rows).
5. **`not_usable` EXCLUDES a record. It is never a zero.** This is the load-bearing rule — and the one thing we
   got wrong first (`REPORT.md` §8.9.1). Frames a human could not count are dropped as `reason = not_usable`: a
   zero is a claim about the cabinet, "not usable" is a claim about the photo. The first pass scored 8 test + 5
   val frames as zero-cartridge frames, and that one rule did four things: it manufactured most of the count error
   (headline "2.10 MAE over 10 images" was mostly a false-positive tally on uncountable photos); it made **exact
   inventory look excellent for any run too timid to fire** (0.778 "7 of 9 exact", while `D1`/`S7`/`S3`/`S1`
   posted 0.889 while being 4.3–4.6 cartridges wrong on the two stocked frames); it **inverted the ranking** ("whole
   cartridge wins", `S2` 2.10 vs `G2` 2.70, which became `G2` 0.500 vs `S2` 2.000 on the two usable photos); and it
   poisoned threshold selection, since the grid had been fitted on 6 val "counts" of which 5 were fake zeros.
   Fixing it — one rule, in `score_all.py` + `quiz/to_coco.py` + `finalize_after_gt.sh` + tests — retracted most of
   the earlier headlines and reordered the 13 localizers. **Budget for this class of bug in your review.**
6. **Thresholds on val only; galleries train-only; CIs over groups.** `score_all.py` grid-selects `score_thr` (then
   `identity_thr` from `{0, 0.25, 0.5, 0.75}`) by minimising **validation** counting error on **usable** val
   frames; test is never consulted. `freestyle/eval/` reports AP50/AP50:95, P/R/F1 at the operating threshold, ID
   top-1 over boxes matched at IoU ≥ 0.5 (GT `unknown` excluded), per-class and total count MAE, exact-inventory
   rate, and **1,000-replicate bootstrap CIs resampled by group** (seed 42). Anything needing a complete answer key
   is computed only on images without `counts_mismatch` — hence exact inventory and per-class MAE still have a
   **1-image** denominator (`002.jpg`), reported rather than averaged away.
7. **Boxes stay model-proposed.** All 48 `data/gt/test.json` annotations carry `box_source = "model"` and 47 carry
   `identity_source = "human"`, so AP50 measures agreement with human-*filtered* model boxes, not independent box
   GT — and a cartridge the labeller never proposed can only enter GT as a human-drawn box (no drawing pass was
   run). `to_coco` also writes `<split>_counts.json` flagging `counts_mismatch`: that is the trigger for a
   review-app box pass (`freestyle.review.server`, `REVIEW_APP.md`), not for trusting the count.
8. **One command re-scores everything.** `scripts/finalize_after_gt.sh [--dry-run|--skip-quiz]`: validate → (quiz)
   → **sufficiency gate on usable frames** (hard ≥ 2 test and ≥ 1 val with a real human count; `THIN EVIDENCE`
   warning below 5; a "not usable" answer never satisfies the gate; exit 3 otherwise) → `to_coco` → `score_all`
   (1k bootstrap) → report placeholder diff → export the winning bundle (lowest test total MAE at `pair=off`, ties
   by identity) → CLI demo. Re-running the *same* answers changed nothing; answering two more test counts produced
   the current 3-photo table. That property — deterministic re-scoring from stored answers — is what makes the
   correction loop safe.

---

## 6. Training and Kubernetes (the parts worth copying)

**Detector training.** `freestyle/train/train_detector.py` calls `rfdetr` (`RFDETRNano|Small|Medium|Large|Base`)
or Ultralytics YOLO with an explicit `resolution`, on a **tile-exported COCO dataset**
(`freestyle/train/export_tiles.py`: `tile 1024`, `overlap 0.25`, `min_visible 0.6`, `class_agnostic` → every box
is class 1 `cartridge`). A box that keeps less than 60 % of its area inside a tile is **masked out** (that region
is filled with the tile's channel means) rather than labelled as a truncated object. A deterministic **group**
holdout of ~1/5 of the *train* groups supplies the early-stopping split, so experiment val/test never leak into
fitting (`freestyle/experiments/entry.py:stage_train`).

**Single-class / RF-DETR gotchas (these bit us twice).**

- RF-DETR 1.12.1 head indices are **zero-based over sorted training categories**, so a checkpoint without its
  mapping silently re-labels classes. We write the mapping into every `.pth` —
  `freestyle_category_names = {1: "cartridge"}` and `freestyle_label_to_category = {0: 1}` — and
  `RFDetrPredictor` **refuses to load** a checkpoint lacking it (`freestyle.train.recover_mapping` fixes old
  ones; the audit confirmed `D1` was *not* shifted).
- For a **single-category** checkpoint the classifier head is `(2, 256)` — one foreground plus a **no-object
  slot**. Below `score_thr ≈ 0.25` the postprocessor returns that slot as a class and inference raised
  `Unknown RF-DETR detector class index: 1`. Fixed by dropping the slot for single-class checkpoints; the earlier
  bundle still shipped the conservative threshold. **Fail loudly; never modulo an index back into range.**
- Trainer defaults are wrong for this task: the 704² input cap, zero-box frames dropped (→ no negatives →
  hallucinated cartridges on `no_cabinet` frames), `HorizontalFlip` (mirrors shelf side) and `HueSaturationValue`
  (scrambles brand colour). Our policy: no flip, no hue jitter, negatives kept. Copy-paste augmentation (`S3`,
  `S7`) gave the best model-label AP50 (**0.718**) and the most `FP:duplicate` (16) with no count gain — and it is
  the most expensive thing per run (427.3 s vs 289.0 s at the same model/epochs).
- Face labels need a "one face per leaning column" guard **with a vertical-gap guard**, else a fanned bottom row
  chains 17 real faces into one "column". 53 residual duplicate pairs were **flagged for humans, not
  auto-deleted**, because the same geometry also describes a genuine back-row face.

**Job plumbing** (`k8s/README.md`). Everything is `kubectl` against the home cluster context, namespace
`default`; objects are labelled `app=vision-intern` + `vision-intern/{job,gpu}` and annotated with an owner prefix
and a `run-id`. The flow:

```
k8s/stage-data.sh                     # private data + repo baseline -> per-node PVCs
uv run python -m freestyle.experiments.launch configs/experiments/G2_rfdetr_small_faces.yaml --dry-run
k8s/submit.sh <name> <gpu> --mem <MiB> --mode hami|share|none -- <command>
kubectl --context <home> -n default logs -f job/<name>
k8s/collect.sh <name>                 # -> runs/<name>/, refuses a non-empty destination
```

Non-negotiables, each paid for by an adversarial review round (`REPORT.md` §8.8):

- **Provenance, not vibes:** image pinned by tag + digest; the repo reaches the cluster as a tarball whose
  **SHA-256 is verified twice** (workspace pod, then inside the Job); `provenance.json` records run id, tarball
  hash, git sha + `git_dirty` + `git_diff_hash`, image, gpu, mode, vram; `env.txt` records `pip freeze` + the
  kubelet-reported image id; the run-id suffix (`-<8 hex>`) hashes tracked *and* untracked files. **Private data
  mounts read-only** (`EROFS` on write), outputs live on a separate PVC, and `collect.sh` verifies per-file
  SHA-256 before publishing atomically.
- **No surprise deletions or silent over-commitment:** `--dry-run` mutates nothing; `--replace` refuses to delete
  any Job that does not carry our labels (an earlier version could delete an unrelated Job); `auto` GPU mode
  **fails closed** rather than falling into unisolated sharing; `share` mode self-enforces a PyTorch allocator cap
  via an injected `sitecustomize.py`; the Hugging Face token is mounted only for configs that ask for it.
- **A GPU window is only worth holding while it can change a decision** — window #2 closed after ~12 of 60 offered
  minutes because the answer key was model-made. Two operational lessons: prune intermediate checkpoints (each
  Lightning `.ckpt` is ~0.5 GB and filled the workstation disk), and drive the "restore the paused serving model"
  timer **outside** the agent session (the in-session reminder never fired; the card sat idle ~2 h).

**Frozen bundle format + integrity.**
`freestyle.artifacts export --run runs/<id> --name <bundle> --identifier '<json>' --counting '<json>'`
writes 3 files + a manifest: `pipeline.yaml` (localizer / identifier / counting),
`detector/checkpoint_best_total.pth` (**127,904,367 B**, sha256 `5f7f0bc9…`), `classes.json` (1,431 B: catalog→id
map, display names, detector classes), and `manifest.json` (run id, git sha, thresholds, reader id, a SHA-256 per
file, and the run's metrics block **explicitly caveated "vs model labels, NOT human GT"**).
`uv run python -m freestyle.artifacts verify rfdetr-faces-final` → `OK: rfdetr-faces-final (3 files verified)`,
and verification also runs automatically on load. No Hub, no registry: the weights move as files. **Exporter
trap:** `export` copies the *run's* `metrics.json` `score_thr` unless `--counting '{"score_thr":…}'` overrides it,
and `finalize_after_gt.sh` step 6 hardcodes one bundle name and sends no threshold — so a scripted export can fail
to reproduce its own headline (follow-up noted in `REPORT.md` §12.7).

---

## 7. Failure cases and limitations

From `FAILURES.md`, `REPORT.md` §9/§10/§11 and `HOW_TO_RUN.md`'s "honest read":

- **Door-swing blur / unusable frames dominate the corpus.** Blur none/mild/severe = **6 / 48 / 15**; no candidate
  frame exceeds Laplacian variance **26.1**; 3 upside-down + 1 rotated 90°; people in **38 / 69** frames; 9 of 12
  test photos were uncountable by a human. The hard "partial/blurry" subset is therefore **empty** — those views
  are **unmeasured, not measured-and-failed**.
- **Partial frames give a fake-looking FP column.** The photo added last (`065.jpg`) has a human count of 25
  cartridges but boxes for **4**, so every extra box on it is a false positive by construction. Box decompositions
  against it measure the *answer key*, not the detector (FP jumped to 20 / 19 / 16 for `G2` / `S2` / `C1` on that
  one frame).
- **Part 1 / Part 2 numerals are unreadable at this camera's resolution.** The best reader got the digit right on
  **1 of 11** crops a human could name (0.09 [0.02, 0.38]) vs Inkling **0 of 11**; across whole label passes a
  digit came back on **3 of 47** and **2 of 123** two-part crops. The 59 numerals the face labeller claimed are a
  VLM's word for it — no human checked them. **A Part-1/Part-2 inventory split is not available from this camera
  today.**
- **The pair rule is still a hypothesis.** It never lowered identity on any of the 79 identity-defined rows and
  raised it on 12 (one crop on 11 of them), but on the shipped configuration it moves **0** crops, and public
  placement maps show diagram order, not verified physical installation. It ships as `pair_rule: report`.
- **Live duplicate suppression under-counts by 1–3** on the two photos where the live bundle has been measured
  (§4.4), while the scored path is 0–1. `neighbour_vote: report` and the `gap`/`overlap` flags exist so a human
  reviews suspicious rows instead of trusting the count — keep that habit in the product.
- **`unknown` is the biggest per-class error term** (7 on the one per-class photo) and the reader is NNS-skewed: it
  calls `ingredient-cc` a NNS cartridge (3 crops) and red/silver bottom-shelf boxes `hi-c`. `unknown` must be a
  first-class product state (see #30).
- **Face detectors hallucinate faces on structure:** `G1`'s dominant error is `FP:background = 56` (shelf slats,
  door edges, frame corners) and `G2` = 18; it needs negative-aware face training or a minimum-size/aspect gate,
  while whole-box runs instead produce `FP:fragment` (tile-seam slivers). And **zero-shot open-vocabulary does not
  work here at all:** `B1` OWLv2's best prediction score across the whole test set was **0.427**, so it cannot even
  be thresholded into usefulness (count MAE 4.0–14.0).
- **The endpoint is shared and its failure mode is a stall, not an error.** 429 "backend at capacity" is routine (a
  *tiny* probe once took **502.9 s**; another call hung > 14 min); the Collective also answers temporary **404**
  "model is not currently available", which a naive client crashes on — the fix is to retry it.
  `freestyle/collective.py` retries 429 / 5xx / timeouts / capacity-404s with exponential backoff + jitter
  (per-sleep cap 30 s, up to ~30 % random jitter) inside a **600 s budget per call**, keeps **≤ 2 in-flight
  requests**, reads the key at runtime from the environment and never prints or persists it, and records
  latency/usage/attempts per call. `qwen3-8-27b` is a **hard 404** (no vision) — do not treat it as capacity.
- **n = 3, one cabinet, one stocking.** `coca-cola-part1` and both `coke-zero` SKUs **never appear** (3 of 18
  untested); cross-cabinet generalisation, re-stocking and seasonality are unmeasured, and slot-position
  memorisation cannot be ruled out. Privacy: the images show the cabinet and people, so they go only to the
  Collective and the cluster, and every gallery in the docs is a **path** into gitignored trees — never a committed
  asset. The raw package also lacks **capture timestamps, firmware attribution and door-angle offsets** (the data package's own `GAPS.md`),
  so openings cannot be ordered in time.

---

## 8. Implementation plan for Freestyle Inventory

Phased; each phase independently testable. Everything about your existing code is `A?` — confirm before building.

### Phase A — camera and frame selection (highest value per unit of work)

- **A1. Mount the camera fixed**, square to both shelves, no door swing. Justification: 9 of 12 held-out
  door-camera photos were uncountable *by a human*, and the sharpest frame in the corpus scores 26.1 on a scale
  where ≥ 20 is what we call "sharp" — nothing reaches crisp.
- **A2. Capture a burst per opening and pick the sharpest frame**, showing the operator *why* it was picked. Reuse
  the audit's cheap CPU metrics (`freestyle/audit.py`): **Laplacian variance** at full res and on a 512 px proxy,
  luma, and a 64-bit **pHash** (`hash_size 8`) for near-duplicate clustering (Hamming ≤ 8 clustered 32 of 69
  images into 9 groups). Optionally keep the VLM scene triage (`cabinet_full` / `cabinet_partial` / `no_cabinet` /
  `occluded`, `motion_blur` none/mild/severe, `person_visible`, `upside_down`).
- **A3. Detect rotation explicitly** (3 upside-down + 1 90°-rotated frames in the corpus) and auto-correct or
  reject; `infer_pairs` even takes an `upside_down=True` reversal.
- **Acceptance:** each opening stores the chosen frame id, its sharpness score and the runner-ups, so a human can
  reproduce "this was the best frame" from the stored numbers.
- `A?` Is there already a capture/ingest path and an "opening" entity to hang frames on, or must one be created?

### Phase B — serve the detector: `count(image) -> {...}`

- **B1. Port the bundle loader** (`freestyle/artifacts.py`) — small and self-contained: verify SHA-256 of every
  file against `manifest.json`, load `pipeline.yaml`, build localizer + identifier + counting knobs. CPU is fine:
  **~1.7–1.8 s localize + ~0.5–0.6 s dedup per photo, 1.26 GB peak RSS**; `--device cuda` collapses the detector
  to ~0.24 s/image.
- **B2. Expose exactly the §3 contract** so scoring, storage and UI speak one shape:
  `count(image) -> {counts, unknown, flags, timings_ms, detections, model}` with `counts` keyed by SKU id at the
  API boundary and display names mapped only at the edge (our CLI returns display names — friendly, lossy for
  code).
- **B3. Never re-encode or resize stored images; keep all boxes in original pixels.** Preserve the two thresholds
  separately — a raised pipeline `score_thr` cannot bring back boxes the detector already dropped at its per-tile
  floor.
- **B4. Reuse the counting block verbatim:** `max_rows: 2`, suppression `0.45 / 0.70 / 0.30` at x-overlap `0.50`,
  `shelf_hint: true`, `neighbour_vote: report`, `pair_rule: report`. Each of those was a bug fix; re-deriving them
  costs the same lessons again.
- **B5. Re-tune the suppression knobs against real human counts** before quoting any live MAE (§4.4).
- **Acceptance:** on the three labelled photos the endpoint returns 22 / 25 / 28 within ±2 (scored path), the live
  path is measured and published separately, and a corrupted or swapped bundle file fails loudly at load.

### Phase C — the VLM reader

- **C1. Two-stage + shelf hint with `qwen3-8-flash-next`** (family → zoomed numeral): 2× Lanczos for stage 1, the
  bottom-half region at 3× for stage 2, `Do not guess`. Anything below `identity_thr` → `unknown`.
- **C2. `max_tokens` ≥ 4096** for a thinking model (≥ 256 minimum; at 64 it answers nothing), `temperature 0`, and
  thinking-control only via an explicit `extra_body` (the shared client hard-codes two model ids for that).
- **C3. Box conventions:** if you add a VLM localizer/grounding path, prompt **and** parse 0–1000 normalised per
  image/region; `max_side` changes request size only, never the coordinate frame.
- **C4. Transport:** retry 429 / 5xx / timeout / capacity-404 with exponential backoff + jitter, ~10 min budget
  per call, **≤ 2 in-flight requests per process**, per-call latency/usage/attempts logged, key from the
  environment at runtime and never persisted or printed. Budget **3–9 s per cartridge**.
- **C5. Cache replies** by (image hash, box, prompt, model, options) — the Flash re-pass had 54 cache hits and the
  bake-off re-scored from disk with zero new calls, which makes re-scoring free.
- **C6. Stream** identities as they arrive (a stocked photo is 75–225 s); never block a page.
- `A?` Is there a job/queue/worker to hang an async per-crop fan-out on, or does the current code call models
  synchronously inside a request?
- **Acceptance:** induced 429s show up as retries in logs, not failures; a capacity stall degrades to "counts still
  arriving / previous complete set still shown", never an error page or a partial write.

### Phase D — store results and corrections

- **D1. One record per opening per model run:** counts + `unknown` + flags + per-detection boxes + provenance
  (bundle name, git sha, thresholds) + timings + the input frame id and its sharpness. Model output is a
  **proposal**; the corrected numbers are the record.
- **D2. Corrections table:** one row per correction with `opening_id`, `detection_id` (or a per-shelf total),
  `previous_value`, `corrected_value`, `corrected_by`, `at`, and a `reason` — one of `confirmed`,
  `class_corrected`, `part_corrected`, `not_cartridge`, `box_covers_2_plus`, `box_cuts_cartridge`, `not_usable`.
  Mirror the quiz answer semantics (§5.3) so one export path rebuilds ground truth.
- **D3. `not_usable` excludes; it is never a zero** — no `count = 0` row, no inventory write, no reorder trigger,
  and it must not satisfy any "we have a count for this opening" query.
- **D4. Keep `unknown` as data,** not as 0, so a human can resolve it later (that queue is Retraining).
- **Acceptance:** every displayed count is traceable to a model run *and* to a correction, and marking a frame
  "not usable" removes it from all aggregates instead of creating a zero-inventory day.

### Phase E — the correction → retraining loop (pairs with #30's Retraining page)

- **E1. Select questions by model uncertainty + class scarcity** (§5.4): crops the reader is unsure of or whose
  numeral was unreadable, then classes with too few human examples. **Never** route a measurement/eval item into a
  training pool.
- **E2. Split discipline:** the unit is the **opening**, not the crop; freeze test openings once verified;
  `train`/`val` may contain near-duplicates of each other but **test must not** (verify pHash Hamming ≤ 8 against
  test). A gallery must never contain the query's own opening — our pipeline *raises* if it does, and a review
  round found exactly that leakage.
- **E3. Two loops, two costs:** (a) cheap — human crop labels refresh an identifier gallery / reader prompts;
  (b) expensive — re-tile + retrain the detector as a cluster Job and re-verify thresholds. Keep both off the
  online path.
- **E4. Threshold re-selection belongs here:** choose on **usable validation openings only**, by counting error —
  never on test, never fitted to frames excluded as unusable.
- **E5. Human labour is the bottleneck; plan the queue by value:** ~180 questions in ~20 minutes produced all the
  human evidence in this project, and only **11** usable identity labels came out of the 60 train questions. Give
  every tap a purpose and treat "can't tell" as a first-class answer.
- **Acceptance:** a labelled correction changes a *future* run's output, and a scored held-out measurement shows
  total count MAE did not regress.

### Phase F — re-scoring when new labelled photos arrive

- **F1. Adopt the finalize-script pattern:** one idempotent command, ordered stages, a hard **sufficiency gate**
  (≥ 2 usable test openings, ≥ 1 usable val opening, loud `THIN EVIDENCE` below 5), a `--dry-run` that mutates
  nothing, then re-score → report → export the winning bundle → verify checksums → demo.
- **F2. Score with exactly the code path you ship.** Our worst self-inflicted gap is that scoring counted raw rows
  while the CLI also suppressed duplicates (§4.4). Either the scorer applies the same suppression and shelf refit,
  or the live path is measured and published separately.
- **F3. Keep generated results in version control** (`RESULTS_GT.md` + `results_gt.json`, 184 rows plus per-class
  rows) and leave `<!-- GT-PENDING: … -->` markers in prose so a re-score tells you which sentences need new
  numbers.
- **F4. Keep a correction history** listing retracted claims and why (`REPORT.md` §8.9.1). Retracting in place,
  loudly, is what kept this project honest.
- **Acceptance:** adding N new verified openings and re-running the script reproduces every old number unchanged
  (same seed, same answers) plus new rows, and it refuses to run when the gate fails.

### Phase G — acceptance criteria for the whole feature

1. Counts land within **±2 cartridges** per photo on ≥ 5 usable openings from a **fixed** camera, measured on the
   shipped path (not the scoring path).
2. `unknown` is displayed and stored as its own state; no SKU count is ever inferred for it.
3. Part 1 vs Part 2 is **not** presented as reliable from this camera (report-only flag) until a human
   numeral-accuracy number above ~0.5 exists on ≥ 20 crops.
4. Reader p95 latency per opening ≤ 5 min with ≤ 2 in-flight requests; capacity stalls are absorbed by retries,
   not surfaced as failures.
5. Every count on screen names the model run that produced it (bundle + sha + thresholds).
6. `not_usable` never appears as zero anywhere (UI, aggregates, reorder logic, history).
7. Thresholds and every reported metric are reproducible from stored answers by one command.
8. A per-opening sharpness score is stored and shown, and the pipeline is measured separately on **sharp** vs
   **soft** frames — those two populations differ more than any model choice in this project.

---

## 9. Gotchas / hard-won lessons (each one cost real time)

- **Thinking models need a token budget.** At `max_tokens ≤ 64` they return empty text with
  `finish_reason=length`: use **≥ 256** for short answers, 4096–8192 for box lists, and always pass it
  explicitly — upstream defaults are keyed on the *model name* (`lfm3-vl`), so a new model inherits 1024 silently.
- **Truncation is invisible unless you read `finish_reason`:** boxes a judge reply never reached are `unjudged`,
  not `incorrect`, and a truncated detect reply can self-heal via one depth-1 quadrant split.
- **VLM boxes live on a 0–1000 grid** (§3.7): per region, prompt *and* parse normalised, never rescale by the
  sent-vs-original size ratio.
- **RF-DETR indices are zero-based over sorted categories.** Ship the mapping inside the checkpoint and fail loudly
  without it; drop the single-class head's **no-object slot**; never modulo an unknown index back into range.
- **`not usable` ≠ 0.** One conflation of those two re-ranked 13 localizers and invalidated most headlines.
- **Model labels are never GT.** Even a human-confirmed crop keeps `box_source = "model"`, so AP50 measures
  agreement with the labeller's drawing habits. Track `box_source` and `identity_source` separately, and never let
  a `partial` / `box covers 2+` answer promote a wrong model guess to a human identity (a review found exactly
  that).
- **Keep phone/reference photos out of training and out of test** — ours ran as an unscored reference (26/24 vs
  25/18 boxes); sharp hand-held frames would leak a different capture geometry into every metric.
- **Recall is fixed at labelling, and single-shot detection emits no confidence.** The judge can only delete, so a
  box the labeller never proposed can only enter GT as a human drawing; get a `score` from multi-run fusion
  (support = fraction of runs agreeing) or you have nothing to threshold or rank.
- **Same-label-only NMS is a trap with 18 look-alike classes**; cross-class tile-seam duplicates need
  class-agnostic suppression (that is what the `suppress_*` knobs became).
- **Never sum frames of one burst.** Use `max` / `median` / `weighted_mode`, knowing `max` amplifies whichever
  frame the detector liked best.
- **Fisheye + the leaning bottom row is where everything breaks:** whole boxes overlap (neighbour IoU 0.201 vs
  0.119 for faces), the 2-high stack fakes a third shelf, and the *face*, not the box, carries the identity.
- **Two-stage + shelf hint beats one-shot by a lot** (0.18 → 0.51 → 0.56 for Flash Next, §4.2) and costs no
  training; contact-sheet identification is useless (0.00–0.21, 59–100 % abstention).
- **Bigger tiles helped on every axis** — AP, count MAE *and* latency (§3.1). Re-sweep tile size before accepting
  any other detector decision.
- **Embedding galleries don't transfer across label spaces** (kNN over face embeddings: 0.034), and a class-skewed
  gallery decides every ambiguous crop (60 of 139 gallery crops were NNS → "22 NNS" on a frame holding ~7). Balance
  galleries (≤ 10 crops/class) and let the VLM own the brand decision.
- **Thresholds fitted on fake data select fake operating points** (one run picked `0.95` to stay quiet on "empty"
  frames), and there is no free label space: a face detector invents faces on shelf slats (`FP:background 56`) while
  a whole-box detector produces tile-seam fragments.
- **`unknown` is an output, not a bug.** Any change that lowers it must be re-checked against human answers —
  guessing is the cheapest way to "improve" that number.
- **Review the scoring code as hard as the model code.** Five adversarial reviews found gallery leakage, an
  `identity_thr` defeated by normalised probabilities, string image ids that silently dropped 100 % of predictions,
  a `pair=on` that was a 100 % no-op, a `--dry-run` that could delete someone else's Job, and the
  zero-vs-unusable conflation — each reproduced on synthetic CPU data before being fixed.
- **Cluster discipline:** verify the tarball SHA-256 twice, mount private data read-only, keep outputs on a separate
  PVC, pin the image by digest, refuse to reuse unlabelled objects, prune intermediate checkpoints (~0.5 GB each
  filled the disk), and run the "restore the paused GPU tenant" timer **outside** the agent session — the
  in-session one never fired and the card sat idle ~2 h.
- **Endpoint hygiene:** capacity 404s and 429s are normal; low concurrency, jittered backoff, disk-cached replies,
  and never write model output under `data/gt/`.

---

## 10. Open questions / assumptions for the implementer

1. `A?` What is the current capture path (camera model, mount, trigger, burst length, retention rules)? Only **54
   of 1,383** declared frames survived retention on our side — where are yours being dropped, and can the burst be
   kept?
2. `A?` Is there a first-class "opening" (door event) entity with per-opening timestamps? Our raw package had
   none (no timestamps, no firmware attribution, no door angle), and Trends work needs them.
3. `A?` What is the SKU master-data shape? Ours is `catalog_items.json` with `id`, `name`, `aliases`,
   `color_hint`, `shelf_hint`, `active`. Two-part brands need `family` + `part` for the reader and the pair rule
   to work at all.
4. `A?` Where should inference run — app container, worker, or cluster? CPU-only is proven (1.7 s localize +
   API-bound reader, 1.26 GB RSS); the detector needs a GPU only for throughput.
5. `A?` Can you mount the camera fixed? If not, what sharpness is achievable, and does the reorder flow need a "we
   couldn't count this" state? (That state is mandatory either way.)
6. `A?` Is there an image store that preserves originals with no re-encode? Boxes and annotations are meaningless
   if served pixels differ from stored ones.
7. `A?` What is the privacy posture for cabinet images (people appear in 38 / 69 of ours)? We sent images only to
   the LLM Collective and our own cluster and committed none.
8. `A?` Do a correction UI and an operator role already exist? #30 designs the Retraining page; D2 / E1 / E2 are
   the contracts both sides must agree on.
9. **What would change our model conclusions**, in the order it will probably happen: (i) new photographs from a
   fixed camera — the quiz queue is exhausted, so no re-score can move the counting ranking without new frames;
   (ii) drawing the boxes `065.jpg` never got (4 of 25), which gives identity, per-class and AP a second and third
   frame with no new photograph; (iii) a face-level box-GT pass, the only way to know whether the face detector's
   AP50 deficit is real or a label-space mismatch; (iv) re-tuning suppression on usable photos (§4.4).
10. `A?` Is a Part-1/Part-2 split needed for ordering at all? If the pair is ordered as one unit, that whole open
    problem disappears — and it is the cheapest possible win, which we could not answer from the data.

---

## 11. Links

Repo-relative paths on the fork, branch `freestyle-cartridges` (`dbirks/vision-intern-freestyle-inventory`).

- **Docs:** `docs/freestyle/REPORT.md` (§1.1 headline, §5 upstream reuse, §7 infra, §8.2 human-GT tables, §8.9
  selection + correction history, §9 failures, §11 limitations, §12 commands) · `RESULTS_GT.md` +
  `results_gt.json` (the generated 184-row matrix) · `READER_COMPARE.md` · `ARCHITECTURE.md` (contract) ·
  `HOW_TO_RUN.md` (CLI, bundle export/verify, measured CPU timings) · `GT_PROTOCOL.md` / `QUIZ_APP.md` /
  `REVIEW_APP.md` · `FAILURES.md` · `RESOURCES.md` (every cost, with its source file) · `VISION_INTERN_MAP.md`
  (upstream's 15 named limits `L1`–`L15`) · `llm_collective.md` · `reviews/` · `research/`.
- **Code:** `freestyle/pipeline.py` (orchestration + `Pipeline.run` shape) · `freestyle/infer/detector.py`
  (`TiledDetector`, `RFDetrPredictor`, no-object-slot guard) · `freestyle/vlm_identify.py` (two-stage reader,
  `FAMILY_CUES`, part region) · `freestyle/count/{shelves,pairs,aggregate}.py` · `freestyle/geometry.py`
  (`make_tiles`, `merge_tiled`, `suppress_duplicates`) · `freestyle/collective.py` (keys, retries, `LAST_CALL`) ·
  `freestyle/artifacts.py` + `freestyle/cli.py` · `freestyle/quiz/{build_queue,active,server,to_coco}.py` ·
  `freestyle/experiments/score_all.py` · `freestyle/train/{export_tiles,train_detector,recover_mapping}.py` ·
  `configs/experiments/G2_rfdetr_small_faces.yaml` · `k8s/` · `scripts/finalize_after_gt.sh`.
- **Devlog:** `2026-11-26-rfdetr-beats-zero-shot.md` · `2026-11-27-front-faces-idea.md` ·
  `2026-11-27-scoring-correction.md` (the zero-vs-unusable bug) · `2026-11-27-gpu-window-2.md` ·
  `2026-11-27-final-3-photos.md` (the selection in one screen) · `2026-11-28-phone-reference.md` +
  `2026-11-28-phone-first-look.md` (the unscored phone check).
- **#30** — *Redesign the operator site around one live photo: Now / Retraining / Trends.* That issue owns the
  UI/UX and the Retraining page; this one owns the pipeline, its numbers and the data contracts it needs.
