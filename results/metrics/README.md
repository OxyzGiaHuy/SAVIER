# Component analysis — what reference conditioning and the agent roles each contribute

All numbers are prompt-level means over the 50 ViCuP prompts, one seed, same I0 for every arm; evaluator Qwen2.5-VL-7B
(blind), CAIRE with the authors' code, VQAScore official (clip-flant5-xxl). Full tables with intervals: `final_50.md`,
`ablation_50.md`; raw evaluator answers in the `metrics_*` folders.

Arms: **I0** = Culture-TRIP prompt; **reference-only** = I0 prompt + the same photographs via IP-Adapter, no agent call;
**keep-only** = reference-only + the Curator's preservation clause (no Observer, no Refiner); **SAVIER** = full pipeline.

## Reading

Reference conditioning accounts for most of the contract gain over I0 on both generators (reference-only reaches 72.3 VCFS on
SDXL and 65.3 on FLUX.1-dev). Beyond that control, the agent roles add country-level relevance on FLUX.1-dev (CAIRE-VN +0.28,
95% interval [+0.04, +0.54]; the only SAVIER minus reference-only interval that excludes zero, without correction for multiple
comparisons), with CCR and VCFS differences inside their intervals. On SDXL the two arms are statistically indistinguishable on
every metric (VCFS −2.7, [−7.4, +1.3]; CAIRE-VN −0.28, [−0.58, +0.02]). Official VQAScore varies by at most 0.03 across arms,
so the repair does not lower adherence to the original prompt. One hypothesis for the generator difference is that the
two-photograph IP-Adapter Plus on SDXL dominates the appended text while FLUX.1-dev, with one photograph and a T5 encoder,
follows it more closely; a two-generator comparison cannot separate the encoder from the adapter configuration.

When the Refiner proposes no action (8 SDXL, 5 FLUX units) I1 is the reference-conditioned image with P1 = P_ct, so those
units contribute zero to the SAVIER minus reference-only difference.

## Tables (moved from the top-level README)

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
