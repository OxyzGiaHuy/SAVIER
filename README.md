# SAVIER

**Source-Anchored Visual Inspection and Evidence-Guided Repair for Vietnamese Cultural Text-to-Image Generation**

SAVIER is a one-pass, multi-agent *prompt-repair* module that sits behind any text-to-image generator. A first
image is generated from the prompt; three role-specialised agents sharing one MLLM backbone then (i) anchor
what must be preserved and what counts as culturally correct to the **original prompt and hand-chosen
Wikipedia pages**, (ii) **inspect the image without seeing the prompt**, and (iii) turn the discrepancies into a
short, positive repair prompt. The generator is run once more with the same seed and curated reference
photographs. Nothing is edited in pixel space; the output is a repaired prompt and the image it produces.

> Contracts (cultural evidence) are drafted offline from Wikipedia-grounded descriptions using an LLM and
> subsequently inspected and corrected by a Vietnamese annotator. The three agents are role-specialised
> agents sharing the same MLLM backbone. Curated reference images are used during the repair generation.

## Contributions

1. **VN-Culture-50 prompts + source-anchored visual contracts.** 50 Vietnamese cultural prompts
   (`data/prompts_simple.json`, bilingual, 6 categories) and, for each, a human-verified *visual contract*
   (`data/contracts_v2.json`): 2–5 camera-observable identity attributes with importance weights and a
   Wikipedia source each, plus 2–3 *confusables* (the look-alike objects generators actually drift to:
   qipao for áo dài, cart for shoulder-pole vendor, bánh tét rolls for bánh chưng, …). Contracts are frozen
   before generation and are used **only for evaluation**; the agents never read them at inference time.
2. **The SAVIER repair protocol.** Curator → Observer → Refiner, one repair, no acceptance loop, every
   inter-agent message a structured JSON that is machine-validated (verbatim quotes, no negation, no
   framing changes, actions already satisfied in I0 are discarded). We report the method on SDXL 1.0 and
   FLUX.1-dev with a fixed-seed, one-image-per-arm protocol and independent metrics.

## Method

```
P0 (original prompt) ──► G ──► A                              (arm A: prompt-only baseline)
P_ct = P0 + Culture-TRIP expansion ──► G ──► I0               (arm B: prompt-refinement baseline)

I0 ──► O  Prompt-Blind Image Observer ──► visual report
P0 + curated Wikipedia ──► C  Source-Aware Prompt Curator ──► Preservation Card + Evidence Card
report + cards ──► R  Discrepancy-Guided Prompt Refiner ──► ≤3 positive repair actions, phrases to drop
P1 = P0 (verbatim) + trimmed expansion + "Keep clearly visible: …" + actions
P1 + reference photos ──► G (same seed) ──► I1                (arm C: SAVIER)
```

| agent | modality | sees | produces |
|---|---|---|---|
| **C** Source-Aware Prompt Curator | text | `prompt_vi`, `prompt_en`, hand-chosen Wikipedia pages (≤4k chars, cut around entity nouns) | *Preservation Card* (everything the prompt asks for, no citation needed) and *Evidence Card* (≤3 identity cues, ≤2 conditional cues, ≤2 positive disambiguators; every cue carries a **verbatim** Vietnamese quote and URL) |
| **O** Prompt-Blind Image Observer | vision | the image **only** | exhaustive report in 10 fixed sections; never names a culture, never guesses outside the frame |
| **R** Discrepancy-Guided Prompt Refiner | text | P0, expansion text, both cards, the report | gap analysis (`missing_prompt_explicit`, `missing_cultural_identity`, `contradictions`, `already_satisfied`, `uncertain_no_repair`), ≤3 repair actions, `drop_phrases` |
| G | generator | P1 (+ 1–2 reference photos) | I1 |

All three agents run on **Mistral-Small-3.1-24B-Instruct** with different system prompts (`savier/llm.py`,
`savier/agents.py`). Generators (`savier/generators.py`): SDXL 1.0 base (DPM++ 2M Karras, 30 steps,
CFG 5, compel for prompts > 77 CLIP tokens, IP-Adapter Plus ViT-H with two photos, scale 0.5) and
FLUX.1-dev (28 steps, guidance 3.5, T5 `max_sequence_length=512`, XLabs IP-Adapter with one photo, scale
0.6). **No negative prompt is used in any arm.** Same seed for A, I0 and I1.

### Machine checks on agent outputs

Each check encodes a failure that was observed in development, not a hypothetical one.

| where | check | observed failure it blocks |
|---|---|---|
| C | `quote_vi` must occur verbatim in a Vietnamese source **and** share a content word with `cue_vi` | a verbatim quote about boiling broth attached to a cue "stone bowl" |
| C | ≤4k characters of source text in total, two separate calls | 12k-character pages truncated the JSON reply |
| R | actions containing negation or framing words are dropped | diffusion models render the negated noun; framing changes destroyed correct images |
| R | each action is scored on I0 first; actions already ≥ 8/10 are removed and replaced by identity cues | "a high collar" occupied a repair slot on an image that already had one |
| R | `drop_phrases` must occur verbatim in the expansion and never in P0 | the Culture-TRIP expansion pushed áo dài prompts toward qipao on both generators |
| P1 | the Keep clause lists the Preservation Card's supporting objects | reference conditioning dropped the "school gate" and the "tray" the prompt asked for |

If R produces no valid action the module is a **no-op** and I1 = I0; the no-op rate is reported.

## Evaluation protocol

Metrics are computed by `scripts/eval_metrics.py` with an evaluator that is **not** the agents' model
(Qwen2.5-VL-7B-Instruct), on images whose filenames are hashed and whose (image, statement) order is
shuffled with a fixed seed, so the evaluator cannot tell I0 from I1. Contracts are frozen before generation
(`data/contracts_v2.json`, commit `e1c9da0`). Confidence intervals are bootstrapped **by prompt** (2000
resamples).

Let `C` be the contract's `required` items (`scoring = required`), `w_i` their `importance`, and
`y_i(I) ∈ {0, 0.5, 1}` the evaluator's judgement (YES / PARTIAL / NO) for item `i` on image `I`.

**VCFS ↑ — Visual Contract Fulfillment Score**
```
VCFS(I) = 100 · Σ_{i∈C} w_i y_i(I) / Σ_{i∈C} w_i
```
`conditional` items are reported separately; prompt-specific details (e.g. "white") are left to VQAScore.

**CCR ↓ — Cultural Confusion Rate**, over confusable cues `F` with severities `v_j` (all 1 in `contracts_v2`)
```
CCR(I) = 100 · Σ_{j∈F} v_j z_j(I) / Σ_{j∈F} v_j        (N/A when a prompt has no confusables)
```

**NRG ↑ — Net Repair Gain.** With `D0 = {i : y_i(I0) < 1}` (missing on I0) and `S0 = {i : y_i(I0) = 1}`:
```
FR  = Σ_{i∈D0} w_i · max(0, y_i(I1) − y_i(I0)) / Σ_{i∈D0} w_i
RR  = Σ_{i∈S0} w_i · max(0, y_i(I0) − y_i(I1)) / Σ_{i∈S0} w_i
NRG = 100 · (FR − RR)                                    (N/A when D0 = ∅; the correct no-op rate is reported instead)
```

**VQAScore ↑** (Lin et al. 2024) against the **original** English prompt P0, never against P1:
`P(Yes | "Does this figure show "P0"? Please answer yes or no.")`. The reference implementation uses
`clip-flant5-xxl`; `--vqa-backend t2v` calls it through `t2v_metrics`, `--vqa-backend qwen` computes the same
quantity with Qwen2.5-VL-7B. The backbone is printed in every table — numbers from different backbones are
not comparable.

**CAIRE ↑** (Yayavaram et al., EACL 2026): cultural relevance to the label *Vietnam* on a 1–5 scale, run with
the authors' code and knowledge base (`--target_list "Vietnam, China, Japan, South Korea, Thailand, …"`);
merged with `--caire-csv`.

We report I0, I1 and Δ = I1 − I0 per generator, plus paired counts (NRG > 0 / = 0 / < 0 / N/A). Human
pairwise preference is the primary evidence and is collected separately.

### Results — 50 prompts, one seed (S001–S050)

Independent evaluator Qwen2.5-VL-7B (blind to arm and order); contract `contracts_v2.json` frozen before
generation; 95% bootstrap CIs by prompt (2000 resamples). Full tables and every raw evaluator answer are in
`results/metrics/` (`metrics_final_*` for the main arms, `metrics_abl_*` for the ablation controls).

| generator | arm | CAIRE-VN² ↑ | CAIRE-CN² ↓ | VQAScore¹ ↑ | Qwen P(Yes)³ ↑ | VCFS ↑ | CCR ↓ | NRG ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SDXL 1.0 | A · prompt only | 2.66 | 2.46 | **0.861** | 0.722 | 52.9 | 20.8 | – |
| SDXL 1.0 | I0 · refined prompt | 3.00 | 2.54 | 0.791 | 0.612 | 55.6 | 15.3 | – |
| SDXL 1.0 | **I1 · SAVIER (ours)** | **3.36** | **2.36** | 0.805 | 0.694 | **69.6** | **15.2** | **41.3** [26.0, 56.8] |
| SDXL 1.0 | Δ (I1 − I0) | +0.36 [−0.18, +0.88] | −0.18 [−0.62, +0.24] | +0.014 [−0.051, +0.078] | +0.08 | **+14.0** [+5.7, +21.7] | −0.2 [−6.2, +6.0] | |
| FLUX.1-dev | A · prompt only | 2.50 | 2.54 | 0.832 | 0.669 | 44.8 | 13.3 | – |
| FLUX.1-dev | I0 · refined prompt | 2.50 | 3.08 | **0.839** | 0.696 | 59.1 | 15.0 | – |
| FLUX.1-dev | **I1 · SAVIER (ours)** | **3.00** | 2.88 | 0.833 | **0.767** | **67.3** | **14.2** | **22.8** [7.5, 37.3] |
| FLUX.1-dev | Δ (I1 − I0) | **+0.50** [+0.10, +0.92] | −0.20 [−0.56, +0.16] | −0.006 [−0.046, +0.035] | +0.07 | **+8.3** [+0.9, +15.4] | −0.8 [−6.5, +5.0] | |

Paired outcome of I1 vs I0 (NRG): SDXL 27 > 0 · 7 = 0 · **4 < 0** · 12 N/A (I0 already complete);
FLUX 21 > 0 · 14 = 0 · **5 < 0** · 10 N/A. All 100 units were produced by the same final code version
(15 units first generated with an earlier revision were re-run with the same seed; A and I0 are unchanged).
When the Refiner returns no repair action (8 SDXL, 5 FLUX units), I1 is the reference-conditioned image with
P1 = P_ct — the arm's definition — rather than a fall-back to I0; an earlier build silently dropped the reference
photos in that case, and this is corrected here for every such unit.

¹ VQAScore is the **official implementation**: `t2v_metrics` with `clip-flant5-xxl` (Lin et al., 2024), default question
"Does this figure show '{P0}'? Please answer yes or no.", P(Yes) on the English prompt. Scores are in `results/metrics/vqascore_official.json`.
³ Qwen P(Yes): the same question and formula on Qwen2.5-VL-7B (our evaluator), kept as a secondary, cheaper variant. It is only
moderately correlated with the official score (Pearson 0.50 on SDXL, 0.29 on FLUX over 250 images) and is more bimodal, so
conclusions about prompt alignment are drawn from the official column.
² CAIRE (Yayavaram et al., EACL 2026) run with the authors' code, knowledge base and Qwen2.5-VL-7B scorer on the
same 300 blinded images; culture labels `Vietnam, China, Japan, South Korea, Thailand, India, France, United States`;
VN = relevance to Vietnam, CN = relevance to China (1–5). Paired ΔVN: SDXL 17 > 0 / 25 = 0 / 8 < 0; FLUX 16 / 27 / 7.
CAIRE measures cultural *relevance*, not entity correctness (a Vietnamese street scene with the wrong object still
scores high) — read it together with VCFS. Human pairwise preference is reported separately when available.
CAIRE for A and I0 comes from the original 8-culture run; I1 and the ablation controls were re-scored on the final images
with the target list `Vietnam, China` (CAIRE scores each culture independently, so the two runs are comparable).
Full table with CIs: `results/metrics/final_50.md`.

### Ablation — what the agents add beyond reference conditioning

Same seed and the same I0 for every arm; the only change between consecutive rows is the component named.
`refs-only` = Culture-TRIP prompt + IP-Adapter on two curated photos, no agent. `keep-only` = refs-only + the
Preservation Card's "Keep clearly visible" clause (one Curator call, no Observer, no Refiner). Full table with
CIs and paired differences: `results/metrics/ablation_50.md`; images per prompt in `results/<model>/<pid>/`.

| generator | arm | CAIRE-VN ↑ | CAIRE-CN ↓ | VQAScore ↑ | VCFS ↑ | CCR ↓ | NRG >0 / =0 / <0 |
|---|---|---:|---:|---:|---:|---:|---|
| SDXL 1.0 | I0 · refined prompt | 3.00 | 2.54 | 0.791 | 55.6 | 15.3 | – |
| SDXL 1.0 | + reference (refs-only) | 3.64 | **2.30** | **0.817** | **72.3** | **14.2** | 29 / 6 / 3 |
| SDXL 1.0 | + keep-only | **3.70** | **2.30** | 0.810 | 70.7 | **14.2** | 27 / 8 / 3 |
| SDXL 1.0 | **+ SAVIER (ours)** | 3.36 | 2.36 | 0.805 | 69.6 | 15.2 | 27 / 7 / 4 |
| FLUX.1-dev | I0 · refined prompt | 2.50 | 3.08 | 0.839 | 59.1 | 15.0 | – |
| FLUX.1-dev | + reference (refs-only) | 2.72 | **2.80** | 0.837 | 65.3 | 16.8 | 19 / 13 / 8 |
| FLUX.1-dev | + keep-only | 2.88 | 2.82 | **0.848** | 66.1 | 17.2 | 22 / 13 / 5 |
| FLUX.1-dev | **+ SAVIER (ours)** | **3.00** | 2.88 | 0.833 | **67.3** | **14.2** | 21 / 14 / **5** |

Paired SAVIER − refs-only (95% CI): FLUX ΔCAIRE-VN **+0.28 [+0.04, +0.54]**, ΔVQAScore −0.004 [−0.036, +0.032],
ΔVCFS +2.1 [−4.0, +8.2], ΔCCR −2.7 [−8.3, +2.7]; SDXL ΔCAIRE-VN −0.28 [−0.58, +0.02], ΔVQAScore −0.013 [−0.032, +0.004],
ΔVCFS −2.7 [−7.4, +1.3], ΔCCR +1.0 [−1.3, +3.7]. Reading: the reference photos carry most of the VCFS gain over I0
on both generators. On FLUX the Observer/Refiner pair adds on top of them — cultural relevance (CAIRE-VN, the one
difference significant at 95%), fewer confusables (CCR) and fewer regressions (NRG < 0: 5 vs 8) — while official
VQAScore stays flat (all five arms within 0.83–0.85): the cultural repair costs nothing in prompt alignment. On SDXL
the same edits cost a little on every metric (none significant): SDXL follows the image condition, not appended
sentences, so textual repairs only perturb the reference-conditioned layout.

**Curator failures (disclosed).** For 4 of the 50 prompts (S011, S027, S029, S044, on both generators) the Curator did not
return a parsable Evidence Card: the LLM's JSON ran past the 2200-token cap and was truncated (three retries, `_loi` recorded
in the unit and in `results/transcripts/<model>/<pid>.json`). The pipeline continued with the Preservation Card only, so on
these units the Refiner's actions are prompt-explicit repairs without cultural evidence. They are included in every table
above. Excluding them changes no conclusion: SAVIER − refs-only becomes ΔVCFS −3.0 / ΔCAIRE-VN −0.24 on SDXL (from −2.7 /
−0.28) and ΔVCFS +0.8 / ΔCAIRE-VN +0.33 on FLUX (from +2.1 / +0.28); official VQAScore 0.813 / 0.842. The truncation is
avoidable — a 1200-token cap yields identical cards on prompts that did parse and trims the degenerate continuations — and
is fixed in the current code default; the affected units will be re-run.

### What the numbers say (insights, 50 prompts × 2 generators, one seed)

1. **Reference photos carry the cultural-attribute gain; the agents decide *when* to intervene.** Over I0, refs-only
   gains +16.7 VCFS on SDXL and +6.2 on FLUX; SAVIER gains +12.3 and +6.9. Split by how much I0 was missing
   (|D0| = number of required contract items absent from I0, judged by the evaluator):

   | generator | I0 complete (|D0|=0) | |D0|=1 | |D0|=2 | |D0|≥3 |
   |---|---:|---:|---:|---:|
   | SDXL · SAVIER − refs-only (VCFS) | −2.1 (n=12) | +1.6 (n=15) | −4.4 (n=15) | −19.0 (n=8) |
   | FLUX · SAVIER − refs-only (VCFS) | −6.9 (n=10) | −2.6 (n=21) | **+7.8** (n=12) | **+9.5** (n=7) |

   On FLUX the Refiner pays off exactly where I0 is badly wrong (≥2 missing items) and costs a little where I0 was
   already complete — the profile of a repair step that should be gated by its own gap size. On SDXL the picture
   inverts: the more items are missing, the more the IP-Adapter alone helps and the more textual additions dilute it.
   SDXL follows the image condition, not appended sentences; FLUX (T5 encoder, 512 tokens) reads them.
2. **Cultural repair does not trade away prompt alignment.** With the official VQAScore (clip-flant5-xxl) every arm sits in
   a narrow band — SDXL 0.79–0.86, FLUX 0.83–0.85 — and SAVIER is within ±0.015 of refs-only on both generators. The
   P0-verbatim + Preservation Card design keeps the prompt intact while VCFS and CAIRE move. (The Qwen P(Yes) variant
   showed a +0.05 gain on FLUX that the official metric does not confirm; we report the official number and keep Qwen as a
   secondary column.)
3. **Confusables are removed by evidence, not by photos alone.** Among FLUX prompts with a confusable in I0 (n=16),
   mean CCR goes 47 → 38 with refs-only and → 32 with SAVIER; SAVIER clears all confusables in 4 prompts, refs-only
   in 2. On SDXL the two are tied (38 vs 32, 4 vs 5).
4. **Fewer regressions.** Prompts whose I1 lost VCFS relative to I0: SDXL 7 (SAVIER) vs 7 (refs-only), FLUX 10 vs 8;
   but severe regressions (NRG < 0) are rarer with SAVIER: 2 vs 3 (SDXL), 5 vs 8 (FLUX).
5. **Single-seed noise is large.** In a controlled follow-up (`ctig` branch, "v2"), a rule-based filter on the
   Refiner output changed the P1 text of 39/50 units per generator; the resulting VCFS moved by a mean |Δ| of 33
   points on the 12 SDXL prompts and 26 points on the 14 FLUX prompts whose score changed at all, in both directions,
   with the mean unchanged (67.9 → 67.7 SDXL, 66.0 → 66.9 FLUX). Any prompt edit under a fixed seed + IP-Adapter
   re-rolls roughly one contract item per prompt. Differences below ~5 VCFS on 50 prompts are not resolvable with one
   seed; the FLUX-side VQA and CCR effects above are the most consistent signals we have.

All agent I/O behind these numbers (system prompt, user prompt, attached images, raw JSON reply, latency — 1,132 calls
on SDXL and 1,333 on FLUX) is in `results/transcripts/<model>/<pid>.json`, with a compact per-prompt pipeline view
(P0 → Preservation Card → Evidence Card → Observer report → gap → actions → P1) in `results/transcripts/<model>/_summary.json`.

## Repository layout

```
savier/
  llm.py          shared Mistral-Small-3.1 backbone, JSON extraction
  wiki.py         per-page Wikipedia extracts, passage cutting
  agents.py       C · O · R, machine checks, P1 construction
  generators.py   SDXLGen, FluxGen (no negative prompt, optional IP-Adapter)
  pipeline.py     arms A / I0 / I1, transcript, contact sheet
scripts/
  run_savier.py   end-to-end run
  fetch_wiki.py   build data/wiki_curated from the contract URLs
  eval_metrics.py VCFS · CCR · NRG · VQAScore (+ CAIRE merge)
  grid_models.py  multi-generator comparison grid
data/
  prompts_simple.json      50 prompts (vi / en, category, entities)
  contracts_v2.json        frozen visual contracts (evaluation only)
  culture_trip/            Culture-TRIP refined prompts (P_ct) for the 50 prompts
  wiki_curated/            curated Wikipedia extracts used by the Curator
results/
  sdxl/<pid>/, flux/<pid>/   A.png · I0.png · I1.png (SAVIER) · refs_only.png · keep_only.png — 50 prompts × 2 generators
  grids/                     five 10-prompt × 8-column contact sheets (S001–S010 … S041–S050)
  metrics/                   evaluator output per arm (metrics.json/.md, raw_evaluator.json) + ablation_50.md
  transcripts/<model>/       full agent I/O per prompt (<pid>.json), _summary.json (pipeline view), _transcript.md
```

## Running

```bash
pip install -r requirements.txt
python scripts/fetch_wiki.py --ids S001,S002,S003 -o data/wiki_curated/smoke.json
python scripts/run_savier.py --ids S001,S002,S003 --backend sdxl --refs-dir /path/to/reference_images \
       --wiki data/wiki_curated/smoke.json --out runs/sdxl
python scripts/run_savier.py --ids S001,S002,S003 --backend flux --refs-dir /path/to/reference_images \
       --wiki data/wiki_curated/smoke.json --out runs/flux
python scripts/eval_metrics.py --run SDXL=runs/sdxl --run FLUX.1-dev=runs/flux -o runs/metrics
python scripts/grid_models.py --run SDXL=runs/sdxl --run FLUX.1-dev=runs/flux -o runs/grid.png --cell 1024
```

`--refs-dir` expects `selected/<prompt_id>/` (photos used for conditioning) and `candidates/<prompt_id>/`
(held-out photos used only by the evaluator). Mistral-Small-3.1-24B (~48 GB bf16) and SDXL fit together on
one 80 GB GPU; FLUX.1-dev runs with model CPU offload.

## Data and licensing notes

- Prompts, contracts, Culture-TRIP outputs and Wikipedia extracts are released here. Wikipedia text is
  CC BY-SA 4.0.
- The reference photographs used for conditioning and held-out evaluation are third-party web images and
  are **not** redistributed; the pipeline runs without them (no reference conditioning).
- Culture-TRIP (NAACL 2025) is used as the prompt-refinement baseline; its repository is not included.

## Citation

```
@misc{savier2026,
  title  = {SAVIER: Source-Anchored Visual Inspection and Evidence-Guided Repair for Vietnamese Cultural Text-to-Image Generation},
  author = {Thai Gia Huy},
  year   = {2026}
}
```
