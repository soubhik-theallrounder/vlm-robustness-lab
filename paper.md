# What Accuracy Hides: Decomposing CLIP's Failures on a Controlled Synthetic Benchmark

**Soubhik Das**
soubhik11das@gmail.com · [soubhik-theallrounder.github.io](https://soubhik-theallrounder.github.io)

---

## Abstract

Several of CLIP's compositional weaknesses are individually well established: it localises left and right at chance, it counts poorly and with a bias toward small numbers, and it tolerates photometric corruption far better than geometric corruption. These findings come from separate papers, separate benchmarks and separate protocols. We ask a narrower question: how much of this is visible in the accuracy numbers a robustness benchmark usually reports, and how much needs the distribution of errors?

We build a single controlled testbed in which colour, shape, object count and position are all generated rather than annotated, and evaluate CLIP ViT-B/32 on three tasks under six perturbations at four severities, pooling twelve seeds for 384 scenes per cell and 28,800 predictions. Accuracy reproduces the known results. The error decomposition, which costs no additional inference, shows what accuracy alone does not: attribute errors separate almost perfectly by corruption family (96.3% of low-light errors are colour-only; 100% of blur and pixelation errors are shape-only, with not one colour mistake in 384 scenes each); counting accuracy *rises* 20 points under moderate pixelation while accuracy on three-object scenes falls, because the corruption shifts the model's answer prior rather than improving counting; and the model's chance-level spatial accuracy comes from answering "left" for 88–92% of scenes against balanced data, so the same model would have scored 85% on an unbalanced set.

We do not claim these capability limits as new. We claim that per-condition accuracy is an insufficient reporting format, demonstrate three concrete ways it misleads on one benchmark, and release a harness in which the decomposition is free.

## 1. Introduction

A robustness benchmark typically reports accuracy as a function of corruption severity. The resulting curve answers one question — how much worse does the model get — and leaves several more interesting ones untouched. Which part of the prediction broke? Did the model lose information, or did it fall back on a prior? Does an accuracy gain mean the model improved?

These questions are hard to answer on natural-image benchmarks, because ground truth is annotated rather than known, the corruption interacts with uncontrolled scene content, and a failure cannot usually be attributed to a specific attribute. They become easy on synthetic scenes where every property is generated rather than labelled.

This paper takes that approach. We generate flat-colour scenes with exactly known colour, shape, object count and spatial position, apply six perturbations at four severities each, and evaluate CLIP ViT-B/32 on three separable tasks. Because the generator knows the answer, we can decompose every error rather than only count it.

The contribution is methodological rather than empirical. The capability limits we measure are known (Section 1.1). What we add is a single controlled setting in which all three are measured under one protocol, and a demonstration that each is either invisible in, or actively misrepresented by, the per-condition accuracy that robustness benchmarks conventionally report — while each falls out of the per-prediction records at no extra inference cost.

### 1.1 Relation to prior work

Each capability limit measured here has been reported before, and we reproduce rather than discover them.

**Spatial relations.** Yuksekgonul et al. (2022) introduced the VG-Relations benchmark; subsequent analysis found that CLIP, BLIP, XVLM, FLAVA, NegCLIP and COCO-finetuned CLIP all discriminate left from right at 49–52%, with no scaling trend (Kamath et al., 2023, *What's "up" with vision-language models?*; *What's left can't be right*, arXiv:2311.11477). Our 47.9% [43.0–52.9] sits inside that band. More directly relevant, *Readout Blindness* (arXiv:2610.06324) separates prior effects from genuine guessing on VG-Relation left/right and argues that frozen encoders retain directional information that symmetric scoring rules cancel — a stronger and more mechanistic account than the prior-versus-coin-flip distinction we draw in Section 3.3, and one that partially anticipates it. *When VLMs Destroy What They Know* (arXiv:2610.13910) reports that CLIP ViT-B/32 retains 94% of a bag-of-words signal for colour but 19% for spatial relations.

**Counting.** Paiss et al. (ICCV 2023), *Teaching CLIP to Count to Ten*, established CLIP's insensitivity to object count and introduced CountBench. The bias toward small numbers, and its origin in caption statistics, is documented there and in *Scale Can't Overcome Pragmatics* (arXiv:2602.23351), which notes both that models count small numbers better and that "left" and "right" are the hardest relations. Our clean counting accuracy of 39.8% against 25% chance is consistent.

**Photometric versus geometric corruption.** The asymmetry is reported across tasks and architectures: Tu et al. evaluate 84 CLIP models under ten corruptions and find encoder architecture drives blur sensitivity; Geirhos et al. connect texture bias to blur sensitivity; COD10K-C (arXiv:2606.02603) states the geometric–photometric asymmetry directly for camouflaged object detection, and Degradis (arXiv:2612.20428) finds an analogous dissociation in document retrieval.

What we have not found reported is the *completeness* of the attribute split on controlled scenes — zero colour errors under blur and pixelation at severity 4 across 384 scenes each, and 96.3% colour-only errors under low light — or the non-monotonic counting result of Section 3.2, in which a corruption raises aggregate accuracy by 20 points while lowering it on a subset. Both are small observations. Neither establishes a new capability limit; both illustrate the reporting argument.


## 2. Method

### 2.1 Scenes

Each scene is a 224×224 image containing one to four identical filled shapes on a light grey background (`#ececec`). Colour is drawn uniformly from {red, green, blue, yellow} and shape from {circle, square, triangle}. All scene parameters come from a seeded PRNG, so a seed reproduces a run exactly.

Three task families are generated:

| Task | Question | Candidate set | Chance |
|---|---|---|---|
| Attribute | Which colour-shape combination is shown? | 12 (4 colours × 3 shapes) | 8.3% |
| Counting | How many identical shapes are present (1–4)? | 4 | 25% |
| Spatial | Is the shape in the left or right half? | 2 | 50% |

For counting and spatial scenes, the candidate prompts carry the scene's true colour and shape and vary only in the quantity or the side. This isolates the capability under test: a counting error is a counting error, not a colour error propagating into the count.

### 2.2 Perturbations

Six perturbations at five levels (0 = clean, 1–4 increasing):

| Perturbation | Parameter | Levels 1–4 |
|---|---|---|
| Blur | Gaussian σ (px) | 2, 4, 8, 14 |
| Noise | additive Gaussian σ (8-bit) | 20, 40, 70, 110 |
| Low light | multiplicative gain | 0.6, 0.35, 0.18, 0.08 |
| Low contrast | contrast scale about 128 | 0.6, 0.35, 0.18, 0.08 |
| Occlusion | occluded area fraction | 0.1, 0.2, 0.35, 0.5 |
| Pixelate | intermediate grid (px) | 64, 32, 16, 8 |

The design is **paired**: every scene is evaluated clean and under every perturbation at every severity, so a difference between cells reflects the degradation rather than scene luck.

### 2.3 Model and protocol

We use CLIP ViT-B/32 with int8-quantised ONNX weights (`Xenova/clip-vit-base-patch32`). Images are normalised with the standard CLIP statistics; no resizing is needed, as scenes are generated at the model's native 224×224. Text prompts follow fixed templates — *"a photo of a {colour} {shape}"*, *"a photo of {number} {colour} {shapes}"*, *"a photo of a {colour} {shape} on the {side} side of the image"* — and are embedded once. Prediction is the candidate with the highest cosine similarity to the image embedding.

Each run uses 32 scenes per task. We pool twelve seeds (1–12), giving **384 scenes per cell** and 28,800 individual predictions in total. Accuracy is reported with 95% Wilson intervals.

### 2.4 Reproducibility

The experiment originates as an in-browser benchmark that runs CLIP in WebAssembly. For this paper the harness was reimplemented headlessly in Python with batched ONNX inference, roughly 65× faster, which is what made twelve seeds practical. The reimplementation uses the same PRNG: scene parameters are bit-identical to the browser harness, verified by comparison. Rasterisation uses cairo rather than HTML canvas, so anti-aliased edges differ by a pixel or so, and the blur uses replicate padding at the image border. Both harnesses, the pooled results and the per-prediction records are public.

## 3. Results

![](fig1_degradation.png)

**Figure 1.** Accuracy against severity for each task and perturbation. Shaded bands are 95% Wilson intervals; dashed lines mark chance.

### 3.1 Attribute binding: a clean dissociation

Clean attribute accuracy is 100.0% [99.0–100.0], against 8.3% chance. Degradation is strongly perturbation-dependent. At severity 4:

| Perturbation | Accuracy at sev 4 |
|---|---|
| Noise | 100.0% [99.0–100.0] |
| Low contrast | 95.3% [92.7–97.0] |
| Blur | 84.4% [80.4–87.7] |
| Low light | 71.9% [67.2–76.1] |
| Occlusion | 37.0% [32.3–41.9] |
| Pixelate | 34.1% [29.6–39.0] |

Additive noise at σ=110 — visually severe — costs nothing at all. Pixelation to an 8×8 grid costs 66 points.

The error decomposition is where this becomes interesting. Every attribute error is either a colour error with the shape correct, a shape error with the colour correct, or both.

![](fig2_error_type.png)

**Figure 2.** Attribute errors at severity 4, split by which component was wrong.

The split is near-total and runs in opposite directions:

| Perturbation | Error rate | Colour only | Shape only | Both |
|---|---|---|---|---|
| Low light | 28.1% | **96.3%** | 3.7% | 0.0% |
| Low contrast | 4.7% | 100.0% | 0.0% | 0.0% |
| Blur | 15.6% | 0.0% | **100.0%** | 0.0% |
| Pixelate | 65.9% | 0.0% | **100.0%** | 0.0% |
| Occlusion | 63.0% | 11.6% | 65.7% | 22.7% |

Photometric corruptions that compress the intensity range — low light, low contrast — destroy colour identity while leaving shape perfectly recoverable. Spatial corruptions that destroy high-frequency structure — blur, pixelation — destroy shape identity while leaving colour perfectly recoverable. Not one blur or pixelation error at severity 4 involved a colour mistake, across 384 scenes each.

Occlusion is the only perturbation that produces both kinds of error, which is what one would expect from a corruption that removes a region of the image outright rather than transforming it.

Additive noise is the instructive case: it is the most visually destructive perturbation in the set at severity 4 and the least damaging to the task. Zero-mean noise leaves both mean colour and low-frequency structure intact, and the model is insensitive to the high-frequency content it adds.

### 3.2 Counting: an accuracy gain that is not a capability gain

Clean counting accuracy is 39.8% [35.1–44.8] against 25% chance — above chance, but not by much. The notable feature of the counting panel in Figure 1 is that four of the six curves rise before they fall. Pixelation is the strongest: accuracy climbs from 39.8% clean to **59.9% [54.9–64.7]** at severity 2, a gap whose confidence intervals do not overlap.

Degrading the image makes the model better at counting. Taken at face value this is absurd, and the prediction distribution shows why it should not be taken at face value.

![](fig3_counting_bias.png)

**Figure 3.** Distribution of answers on the counting task, against the ground-truth distribution.

The model carries a prior toward small numbers. On clean scenes it answers 1 or 2 for 66.4% of images, where the truth is 47.1%. Pixelation at severity 2 does not sharpen counting; it moves probability mass from "3" to "4":

| Answer | Ground truth | Clean | Pixelate sev 2 |
|---|---|---|---|
| 1 | 23.4% | 28.1% | 25.8% |
| 2 | 23.7% | 38.3% | 37.0% |
| 3 | 27.6% | 19.3% | **9.4%** |
| 4 | 25.3% | 14.3% | **27.9%** |

Because the ground truth is near-uniform, a prior that answers "4" more often scores better overall. Accuracy broken down by the true count confirms that no counting ability was gained:

| True count | Clean | Pixelate sev 2 |
|---|---|---|
| 1 | 50.0% [39.9–60.1] | 62.2% [51.9–71.5] |
| 2 | 53.8% [43.7–63.7] | 85.7% [77.1–91.5] |
| 3 | 28.3% [20.6–37.5] | **22.6% [15.7–31.5]** |
| 4 | 29.9% [21.7–39.6] | 74.2% [64.7–81.9] |

Accuracy on three-object scenes *falls*. The aggregate gain of 20 points is a redistribution of a fixed answer prior that happens to align better with the evaluation set, not a model that counts better. Had the ground-truth distribution been weighted toward three objects, the same corruption would have registered as a loss.

Occlusion acts in the opposite direction and collapses the prior entirely: at severity 4 the model answers 1 or 2 for 99.5% of scenes and essentially never answers 3 or 4, driving accuracy to 23.7% [19.7–28.2] — below chance.

### 3.3 Spatial localisation: a prior, not a coin flip

Clean spatial accuracy is 47.9% [43.0–52.9] against 50% chance, and the entire spatial panel of Figure 1 is a flat band across all six perturbations and all four severities. The obvious reading is that CLIP cannot do left/right and therefore guesses.

That reading is wrong in a way that matters.

![](fig4_spatial_bias.png)

**Figure 4.** Share of scenes answered "left", against ground truth.

The model answers "left" for **88.3%** of clean scenes and **92.2%** of perturbed scenes, while the ground truth is 51.8% left. It is not guessing; it has a strong fixed preference for one answer, and lands near 50% accuracy only because the evaluation set is balanced. A benchmark that happened to place 80% of objects on the left would have reported this model as a competent localiser at around 85% accuracy.

The flatness across perturbations is then unsurprising: there is no spatial signal being used, so there is none for corruption to destroy. The prior strengthens slightly under degradation, consistent with the model falling back harder on it as image evidence weakens.

## 4. Discussion

The three results share a structure. In each case the headline accuracy number is either uninformative or actively misleading, and the error distribution resolves it.

**Accuracy conflates capability with prior alignment.** The counting result is the sharpest example: a 20-point gain that reverses on a subset and would invert under a different ground-truth distribution. Any benchmark reporting a single corrupted-accuracy figure would have recorded "pixelation improves counting," which is false. Reporting the answer distribution alongside accuracy costs one extra histogram and makes the artefact self-evident.

**Chance-level accuracy has at least two causes.** A model that genuinely guesses and a model with a saturated prior both score 50% on a balanced binary task, and they behave completely differently off-distribution. Distinguishing them requires only the marginal distribution of predictions, which every evaluation already has in hand.

**Error direction localises the failure.** The colour/shape dissociation says something actionable that the accuracy curve does not: if a deployment's images are dim or low-contrast, expect colour confusions and consider not relying on colour terms in prompts; if they are low-resolution or motion-blurred, colour remains trustworthy and shape does not. The same aggregate accuracy drop implies different mitigations depending on which component broke.

For practitioners running model evaluations, the practical recommendation is narrow and cheap: log per-prediction records, not per-condition accuracies. Every analysis in this paper comes from one 28,800-row table that the benchmark could have written at no extra inference cost.

## 5. Limitations

**Synthetic scenes are a probe, not a proxy.** Flat-colour shapes on a plain background isolate the variables but are far from natural images; absolute accuracies here should not be read as predictions of performance on photographs. The dissociations are claims about how this model's failures are structured, not about how often it fails in the wild.

**One model, quantised.** All results use CLIP ViT-B/32 with int8 weights. Quantisation may itself affect robustness, and larger CLIP variants or other architectures may dissociate differently.

**Prompt sensitivity is uncontrolled.** CLIP is known to be sensitive to prompt wording, and a single template per task is used throughout. The counting prior in particular may be partly a property of the phrasing *"a photo of {number} {colour} {shapes}"* rather than of the visual encoder.

**Candidate sets are closed and partially informative.** Counting and spatial candidates supply the true colour and shape. This isolates the capability, at the cost of making the task easier than open-ended recognition.

**Rasterisation differs from the original harness.** Scene parameters are bit-identical to the browser implementation, but shapes are rasterised with cairo rather than HTML canvas and blur uses replicate border padding, so pixel values differ slightly at edges.

**The capability findings are replications.** Sections 3.1–3.3 reproduce results established elsewhere on different benchmarks (Section 1.1). The contribution is the decomposition and the reporting argument, not the discovery of these limits, and the paper should not be read as claiming otherwise.

**Severity ladders are not calibrated across perturbations.** "Severity 4" is not an equal perceptual cost across the six corruptions, so the ranking at a fixed severity should be read as a ranking of these specific parameter settings, not of corruption types in general.

## 6. Conclusion

CLIP ViT-B/32's inability to localise left from right, its weak and small-number-biased counting, and its greater tolerance of photometric than geometric corruption are all established results, and this benchmark reproduces all three. The point of the exercise is what sits underneath them. A fixed answer prior and genuine guessing both read as chance accuracy; a prior shift and a capability gain both read as accuracy going up; and the same accuracy drop under two corruptions can mean colour failed in one case and shape in the other. Distinguishing these requires the distribution of predictions, not the rate of correct ones — information every evaluation already computes and most discard.

The narrow recommendation for practitioners: log per-prediction records. Every analysis in this paper comes from one 28,800-row table produced at no additional inference cost, and two of its three results would have been reported incorrectly from accuracy alone.

---

## Reproducibility

Code, pooled results and per-prediction records: [github.com/soubhik-theallrounder/vlm-robustness-lab](https://github.com/soubhik-theallrounder/vlm-robustness-lab).
Interactive version (runs CLIP in the browser): [soubhik-theallrounder.github.io/vlm-robustness-lab](https://soubhik-theallrounder.github.io/vlm-robustness-lab/).

Model: `Xenova/clip-vit-base-patch32`, int8 ONNX. Seeds 1–12, 32 scenes per task per seed, 384 scenes per cell, 28,800 predictions.

## Appendix A. Full accuracy tables

Accuracy % with 95% Wilson intervals, n = 384 per cell.

**Attribute (colour + shape)** — clean 100.0 [99.0–100.0], chance 8.3

| Perturbation | sev 1 | sev 2 | sev 3 | sev 4 |
|---|---|---|---|---|
| Blur | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 98.4 [96.6–99.3] | 84.4 [80.4–87.7] |
| Noise | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 99.7 [98.5–100.0] | 100.0 [99.0–100.0] |
| Low light | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 86.7 [83.0–89.8] | 71.9 [67.2–76.1] |
| Low contrast | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 95.3 [92.7–97.0] |
| Occlusion | 82.0 [77.9–85.5] | 68.2 [63.4–72.7] | 43.2 [38.4–48.2] | 37.0 [32.3–41.9] |
| Pixelate | 100.0 [99.0–100.0] | 97.9 [95.9–98.9] | 75.0 [70.4–79.1] | 34.1 [29.6–39.0] |

**Counting (1–4)** — clean 39.8 [35.1–44.8], chance 25.0

| Perturbation | sev 1 | sev 2 | sev 3 | sev 4 |
|---|---|---|---|---|
| Blur | 44.8 [39.9–49.8] | 45.1 [40.1–50.1] | 49.0 [44.0–53.9] | 43.8 [38.9–48.7] |
| Noise | 44.3 [39.4–49.3] | 40.4 [35.6–45.3] | 39.3 [34.6–44.3] | 36.2 [31.5–41.1] |
| Low light | 45.1 [40.1–50.1] | 47.4 [42.5–52.4] | 39.1 [34.3–44.0] | 33.6 [29.1–38.5] |
| Low contrast | 44.8 [39.9–49.8] | 44.0 [39.1–49.0] | 42.2 [37.3–47.2] | 34.9 [30.3–39.8] |
| Occlusion | 33.9 [29.3–38.7] | 24.2 [20.2–28.7] | 23.2 [19.2–27.7] | 23.7 [19.7–28.2] |
| Pixelate | 49.5 [44.5–54.5] | 59.9 [54.9–64.7] | 58.9 [53.9–63.7] | 34.9 [30.3–39.8] |

**Spatial (left / right)** — clean 47.9 [43.0–52.9], chance 50.0

| Perturbation | sev 1 | sev 2 | sev 3 | sev 4 |
|---|---|---|---|---|
| Blur | 49.5 [44.5–54.5] | 49.2 [44.3–54.2] | 52.1 [47.1–57.0] | 51.8 [46.8–56.8] |
| Noise | 50.3 [45.3–55.2] | 51.8 [46.8–56.8] | 49.2 [44.3–54.2] | 50.5 [45.5–55.5] |
| Low light | 49.5 [44.5–54.5] | 47.9 [43.0–52.9] | 52.1 [47.1–57.0] | 49.5 [44.5–54.5] |
| Low contrast | 49.5 [44.5–54.5] | 49.0 [44.0–53.9] | 49.7 [44.8–54.7] | 50.5 [45.5–55.5] |
| Occlusion | 48.7 [43.7–53.7] | 50.0 [45.0–55.0] | 49.0 [44.0–53.9] | 51.0 [46.1–56.0] |
| Pixelate | 48.4 [43.5–53.4] | 51.3 [46.3–56.3] | 51.0 [46.1–56.0] | 51.3 [46.3–56.3] |
