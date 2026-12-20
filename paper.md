# What Accuracy Hides: Decomposing CLIP's Failures on a Controlled Synthetic Benchmark

**Soubhik Das**
soubhik11das@gmail.com · [soubhik-theallrounder.github.io](https://soubhik-theallrounder.github.io)

---

## Abstract

A few of CLIP's weak spots are already well known. It can't tell left from right, it counts badly and leans toward small numbers, and it copes with dim or washed-out images much better than with blurry or pixelated ones. Each of these was found in a different paper, on a different benchmark. My question is simpler. If you only look at accuracy, which is what most robustness benchmarks report, how much of this can you actually see?

I built one controlled test set where every scene's colour, shape, object count and position is generated, so the right answer is always known. I ran CLIP ViT-B/32 on three tasks under six kinds of image damage at four strengths, over twelve seeds: 384 scenes per cell and 28,800 predictions in all. The accuracy numbers match what earlier papers found. Looking at the errors themselves, which needs no extra compute, shows three things accuracy hides. First, colour and shape break separately. Under low light, 96.3% of mistakes get the colour wrong and the shape right. Under blur and pixelation, every single mistake gets the shape wrong and the colour right. Second, counting accuracy goes *up* by 20 points under moderate pixelation, yet accuracy on three-object scenes goes down. The model isn't counting better. It just says "4" more often. Third, the model's near-50% score on left/right comes from answering "left" 88–92% of the time on a balanced test set. On a set with most objects on the left, the same model would score about 85%.

I also fit a plain linear probe on CLIP's image embeddings for the same scenes. It reads the count correctly 92% of the time and left/right 91% of the time, where the text prompts get 40% and 48%. So for these two tasks the image encoder has the information. It gets lost when the answer is picked by comparing the image against text prompts.

None of these limits is new, and I don't claim they are. What I'm arguing is that a single accuracy number per condition isn't enough to report. I show three ways it misleads on one benchmark, and I release the code so anyone can get the full breakdown at no extra cost.

## 1. Introduction

Most robustness benchmarks give you one curve: accuracy as the image gets worse. That tells you how much worse the model gets. It doesn't tell you what broke. Did the model lose information, or did it fall back on a habit? And if accuracy goes up, did the model actually improve?

Those questions are hard to answer with real photos. The labels come from people, the damage interacts with whatever else is in the picture, and you usually can't say which part of the answer went wrong. With synthetic scenes they get easy, because the generator knows every property of every image.

So that's what I did. I generated flat-colour scenes where the colour, shape, count and position are known exactly. I applied six kinds of damage at four strengths each and tested CLIP ViT-B/32 on three separate tasks. Since I know every answer, I can look at what each mistake was, not just how many there were.

This is a paper about method. The limits I measure are already known (Section 1.1). What I add is one setup where all three are measured the same way, and a demonstration that the usual accuracy number either hides each of them or gets it wrong. The per-prediction records catch all three, and they cost nothing extra to keep.

### 1.1 Relation to prior work

Every limit I measure here has been reported before. I'm reproducing them, not discovering them.

**Left and right.** Yuksekgonul et al. (2022) introduced the VG-Relations benchmark. Later work found that CLIP, BLIP, XVLM, FLAVA, NegCLIP and a COCO-tuned CLIP all tell left from right only 49–52% of the time, and bigger models don't help (Kamath et al., 2023, *What's "up" with vision-language models?*; *What's left can't be right*, arXiv:2311.11477). My 47.9% [43.0–52.9] falls in that range. Closer to my point, *Readout Blindness* (arXiv:2610.06324) separates a fixed habit from real guessing on VG-Relation left/right. It argues the image encoder does keep direction, and the way answers are scored throws it away. That's a deeper explanation than the habit-versus-guessing split I make in Section 3.3, and it got there first. Section 3.4 checks this on my own scenes and finds the same thing, for counting as well as for left and right. *When VLMs Destroy What They Know* (arXiv:2610.13910) reports that CLIP ViT-B/32 retains 94% of a bag-of-words signal for colour but 19% for spatial relations.

**Counting.** Paiss et al. (ICCV 2023), *Teaching CLIP to Count to Ten*, showed that CLIP barely notices how many objects are in an image, and introduced CountBench. The lean toward small numbers, and the reason for it (captions rarely give exact large counts), is covered there and in *Scale Can't Overcome Pragmatics* (arXiv:2602.23351). That paper also notes that "left" and "right" are the hardest relations. My clean counting accuracy of 39.8% against 25% chance fits.

**Dim images versus blurry ones.** This gap shows up across many tasks and models. Tu et al. tested 84 CLIP models under ten kinds of damage and found the encoder design decides how much blur hurts. Geirhos et al. linked blur sensitivity to models relying on texture. COD10K-C (arXiv:2606.02603) states the gap directly for camouflaged object detection, and Degradis (arXiv:2612.20428) finds a similar split in document search.

Two things I haven't seen reported. One is how complete the colour/shape split is on controlled scenes: zero colour mistakes under blur and pixelation at the highest strength, across 384 scenes each, and 96.3% colour-only mistakes under low light. The other is the counting result in Section 3.2, where damage raises overall accuracy by 20 points while lowering it for one group. Both are small. Neither is a new limit of the model. Both show why accuracy alone isn't enough.


## 2. Method

### 2.1 Scenes

Each scene is a 224×224 image containing one to four identical filled shapes on a light grey background (`#ececec`). Colour is drawn uniformly from {red, green, blue, yellow} and shape from {circle, square, triangle}. All scene parameters come from a seeded PRNG, so a seed reproduces a run exactly.

Three task families are generated:

| Task | Question | Candidate set | Chance |
|---|---|---|---|
| Attribute | Which colour-shape combination is shown? | 12 (4 colours × 3 shapes) | 8.3% |
| Counting | How many identical shapes are present (1–4)? | 4 | 25% |
| Spatial | Is the shape in the left or right half? | 2 | 50% |

For counting and left/right, every candidate prompt already has the right colour and shape. Only the number or the side changes. That way a counting mistake is really a counting mistake, and not a colour mistake leaking into the count.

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

Every scene is tested clean and under every kind and strength of damage. So when two cells differ, it's because of the damage, not because one got easier scenes.

### 2.3 Model and protocol

The model is CLIP ViT-B/32 with 8-bit ONNX weights (`Xenova/clip-vit-base-patch32`). Images use the standard CLIP normalisation. They're generated at 224×224, the model's native size, so nothing gets resized. The text prompts are fixed: *"a photo of a {colour} {shape}"*, *"a photo of {number} {colour} {shapes}"* and *"a photo of a {colour} {shape} on the {side} side of the image"*. The model's answer is whichever prompt is closest to the image.

Each run has 32 scenes per task. I pooled twelve seeds (1–12), which gives **384 scenes per cell** and 28,800 predictions in total. Every accuracy comes with a 95% Wilson interval.

### 2.4 Reproducibility

The benchmark started as a web page that runs CLIP in the browser. For this paper I rewrote it in Python with batched inference. It runs about 65 times faster, which is what made twelve seeds possible. It uses the same random number generator, and I checked that it produces exactly the same scenes as the browser version. The shapes are drawn with a different library, so edges can differ by a pixel, and blur handles the image border slightly differently. Both versions, the pooled results and every individual prediction are public.

## 3. Results

![](fig1_degradation.png)

**Figure 1.** Accuracy against severity for each task and perturbation. Shaded bands are 95% Wilson intervals; dashed lines mark chance.

### 3.1 Colour and shape break separately

On clean images the model gets colour and shape right every time: 100.0% [99.0–100.0], against 8.3% by chance. How much it suffers depends a lot on the kind of damage. At the highest strength:

| Perturbation | Accuracy at sev 4 |
|---|---|
| Noise | 100.0% [99.0–100.0] |
| Low contrast | 95.3% [92.7–97.0] |
| Blur | 84.4% [80.4–87.7] |
| Low light | 71.9% [67.2–76.1] |
| Occlusion | 37.0% [32.3–41.9] |
| Pixelate | 34.1% [29.6–39.0] |

Heavy noise (σ=110) looks terrible and costs nothing. Pixelating down to an 8×8 grid costs 66 points.

It gets more interesting when you look at the mistakes. Each one is either wrong colour with the right shape, wrong shape with the right colour, or both wrong.

![](fig2_error_type.png)

**Figure 2.** Attribute errors at severity 4, split by which component was wrong.

The split is almost total, and it goes opposite ways for different kinds of damage:

| Perturbation | Error rate | Colour only | Shape only | Both |
|---|---|---|---|---|
| Low light | 28.1% | **96.3%** | 3.7% | 0.0% |
| Low contrast | 4.7% | 100.0% | 0.0% | 0.0% |
| Blur | 15.6% | 0.0% | **100.0%** | 0.0% |
| Pixelate | 65.9% | 0.0% | **100.0%** | 0.0% |
| Occlusion | 63.0% | 11.6% | 65.7% | 22.7% |

Low light and low contrast squeeze the brightness range. They wreck colour and leave shape alone. Blur and pixelation wipe out fine detail. They wreck shape and leave colour alone. Across 384 scenes each, not one blur or pixelation mistake at the highest strength got the colour wrong.

Occlusion is the only damage that causes both kinds of mistake. That makes sense, since it deletes part of the image instead of changing it.

Noise is the useful example. At full strength it looks like the worst damage in the set, and it hurts the task the least. Random noise averages out, so the overall colour and the rough shape survive, and the model ignores the speckle on top.

### 3.2 Counting: accuracy goes up, the model doesn't get better

On clean images the model counts correctly 39.8% of the time [35.1–44.8], against 25% by chance. That's better than guessing, but not by much. The odd thing in the counting panel of Figure 1 is that four of the six lines go up before they come down. Pixelation is the biggest case: accuracy rises from 39.8% clean to **59.9% [54.9–64.7]** at strength 2, and the two intervals don't overlap.

So damaging the image makes the model better at counting? That can't be right, and the answers it gives show why.

![](fig3_counting_bias.png)

**Figure 3.** Distribution of answers on the counting task, against the ground-truth distribution.

The model leans toward small numbers. On clean scenes it says 1 or 2 for 66.4% of images, when the true share is 47.1%. Pixelation at strength 2 doesn't make it count better. It just moves answers from "3" to "4":

| Answer | Ground truth | Clean | Pixelate sev 2 |
|---|---|---|---|
| 1 | 23.4% | 28.1% | 25.8% |
| 2 | 23.7% | 38.3% | 37.0% |
| 3 | 27.6% | 19.3% | **9.4%** |
| 4 | 25.3% | 14.3% | **27.9%** |

The true counts are spread almost evenly, so a model that says "4" more often scores higher overall. Splitting accuracy by the true count shows it hasn't learned anything:

| True count | Clean | Pixelate sev 2 |
|---|---|---|
| 1 | 50.0% [39.9–60.1] | 62.2% [51.9–71.5] |
| 2 | 53.8% [43.7–63.7] | 85.7% [77.1–91.5] |
| 3 | 28.3% [20.6–37.5] | **22.6% [15.7–31.5]** |
| 4 | 29.9% [21.7–39.6] | 74.2% [64.7–81.9] |

Accuracy on three-object scenes goes *down*. The 20-point overall gain comes from the model's habit shifting in a direction that happens to suit this test set. If the test set had more three-object scenes, the same damage would have shown up as a loss.

Occlusion pushes the other way. At full strength the model says 1 or 2 for 99.5% of scenes and almost never says 3 or 4. Accuracy drops to 23.7% [19.7–28.2], below chance.

### 3.3 Left and right: a habit, not a guess

On clean images the model gets left/right right 47.9% of the time [43.0–52.9], against 50% by chance. The whole spatial panel of Figure 1 is flat across every kind and strength of damage. The obvious reading is that CLIP can't do left/right, so it guesses.

It isn't guessing, and that matters.

![](fig4_spatial_bias.png)

**Figure 4.** Share of scenes answered "left", against ground truth.

The model says "left" for **88.3%** of clean scenes and **92.2%** of damaged ones, when only 51.8% of the shapes are on the left. It has a strong habit of picking one answer, and it only lands near 50% because the test set is balanced. Put 80% of the objects on the left and the same model would score about 85% and look like it understands position.

That also explains why the line is flat. The model isn't using position at all, so there's nothing for the damage to destroy. The habit gets a little stronger as the image gets worse, which fits a model leaning harder on it when it can see less.

### 3.4 The image knows more than the answers show

Sections 3.2 and 3.3 show the model answering badly. They don't say whether the image embedding is missing the information or whether it's there and the prompt comparison can't use it. A linear probe can separate the two.

For every scene I saved CLIP's 512-number image embedding, clean and under every kind and strength of damage. That's the same 28,800 images as the main run. Then I trained a logistic regression to predict the count (1 to 4) or the side (left or right) straight from the embedding. Two rules kept this honest. First, all copies of a scene, clean and damaged, stay on the same side of every train/test split, using five folds grouped by scene, so the probe never sees a damaged version of a test scene. Second, the regularisation strength is picked inside each training fold with its own three-fold split, never on the test scenes. The main probe was trained on clean images only, then tested on clean and damaged ones. A second version also saw the damaged copies of its training scenes.

![](fig5_probe.png)

**Figure 5.** Prompt scoring against a linear probe on the same image embeddings. Probe accuracy is from five-fold cross-validation grouped by scene, 384 scenes per task. In the table, prompt intervals are the Wilson intervals used elsewhere in the paper. Probe intervals are 95% bootstrap intervals over scenes, taken from a run with the regularisation fixed at the value the inner folds picked in 19 of 20 cases.

| Task | Prompt scoring, clean | Probe, clean | Probe on damaged (trained on clean) | Probe on damaged (trained on clean + damaged) | Most common answer |
|---|---|---|---|---|---|
| Counting | 39.8% [35.1–44.8] | 91.7% [88.5–94.3] | 64.3% | 87.9% | 27.6% |
| Left / right | 47.9% [43.0–52.9] | 91.4% [87.8–93.5] | 62.9% | 84.1% | 51.8% |

The difference is large. On clean images the probe gets the count right 92% of the time and the side right 91% of the time. The prompts manage 40% and 48% on the very same images. The embedding clearly holds both. The loss happens when the image is compared with sentences like *"a photo of three red circles"* or *"a red circle on the left"*. This matches the *Readout Blindness* argument for left and right, and here it holds for counting too.

I checked one obvious shortcut. More objects means more coloured pixels, so a probe could guess the count from how much of the image is filled in. Using only the share of non-background pixels, the same kind of classifier gets the count right 37.5% of the time, well short of 92%. For left and right the shortcut doesn't apply, because both sides have the same amount of shape.

Damage tells a second story. A probe trained only on clean images falls to 64% (count) and 63% (side) on damaged ones. Train it on damaged copies as well and it recovers most of that, to 88% and 84%. So most of the information survives the damage. It just ends up somewhere else in the embedding, where a boundary drawn on clean images can't find it. Occlusion is the exception. Even the probe trained on damaged images drops to 53% on counting at full strength, which makes sense, since covered objects are actually gone from the picture.

Colour and shape are a useful check here. Prompt scoring already gets them right on every clean scene, and so does the probe. The probe doesn't find hidden skill where the prompts were already fine.

## 4. Discussion

All three results work the same way. The accuracy number either tells you nothing or tells you something false, and the mistakes themselves tell you what's going on.

**Accuracy mixes up skill with habit.** Counting shows it most clearly. There's a 20-point gain that reverses for one group and would flip entirely on a different test set. A benchmark that reports one accuracy figure per condition would have written "pixelation improves counting," and that's false. One extra chart showing which answers the model gave would have made the problem obvious.

**A score at chance can mean two different things.** A model that really guesses and a model that always picks the same answer both score 50% on a balanced yes/no task. On any other data they behave completely differently. Telling them apart only needs a count of how often each answer was given, and every evaluation already has that.

**The kind of mistake tells you what to fix.** The colour/shape split is something you can act on. If your images are dark or low-contrast, expect colour mix-ups and don't lean on colour words in your prompts. If they're low-resolution or blurred, colour is still reliable and shape isn't. The same drop in accuracy needs a different fix depending on what broke.

**Low accuracy doesn't mean the model can't see it.** Section 3.4 shows counting and left/right sitting at 40% and 48% while the image embedding holds both at over 90%. If you only score with prompts, you'll blame the vision side for what is really a problem with how the answer is read out. A probe takes seconds to fit and tells you which one it is.

If you run model evaluations, my advice is simple and cheap: save every prediction, not just the accuracy for each condition. Everything in this paper comes from one table of 28,800 rows that the benchmark could have written for free.

## 5. Limitations

**These are test scenes, not real photos.** Flat shapes on a plain background make the variables easy to control, but they look nothing like real images. Don't read these accuracies as predictions for photographs. The results are about how this model's mistakes are structured, not how often it fails in practice.

**One model, compressed.** Everything here uses CLIP ViT-B/32 with 8-bit weights. The compression might change how robust it is, and bigger CLIP models or other architectures might behave differently.

**I didn't vary the prompts.** CLIP is sensitive to wording, and I used one prompt template per task. The counting habit in particular could come partly from the phrasing *"a photo of {number} {colour} {shapes}"* and not only from what the model sees.

**The answer options give some help.** For counting and left/right, the options already include the right colour and shape. That keeps the test focused, but it makes the task easier than open-ended recognition.

**The images differ slightly from the browser version.** The scenes are identical, but the shapes are drawn with a different library and blur treats the border differently, so pixels at the edges can differ a little.

**A probe shows the information is there, not that the model uses it.** The probe is trained on these exact scenes, so 92% is the best a linear readout can do here. It isn't what CLIP does on its own. It also only covers four counts and two sides on plain backgrounds, which is far easier than real photos.

**The model's limits are already known.** Sections 3.1–3.3 reproduce results other people found on other benchmarks (Section 1.1). What this paper adds is the breakdown of mistakes and the argument about reporting, not the discovery of the limits.

**The strength levels aren't comparable across kinds of damage.** "Strength 4" of blur isn't the same amount of harm as "strength 4" of noise. So the ranking at a given strength is a ranking of these exact settings, not of the damage types in general.

## 6. Conclusion

It's already known that CLIP ViT-B/32 can't tell left from right, counts badly with a lean toward small numbers, and handles dim images better than blurry ones. This benchmark finds all three again. What I care about is what's underneath. A fixed habit and real guessing both look like chance. A shifted habit and a real improvement both look like accuracy going up. And the same drop in accuracy can mean colour failed in one case and shape in another. You can only tell these apart by looking at which answers the model gave, not just how many it got right. Every evaluation already has that information, and most of them throw it away.

So: save every prediction. Everything in this paper comes from one table of 28,800 rows that cost nothing extra to produce, and two of the three results would have been reported wrong from accuracy alone. And for counting and left/right, the low score isn't even the image encoder's fault. The information is in the embedding, and a simple probe reads it out at over 90%.

---

## Reproducibility

Code, pooled results and per-prediction records: [github.com/soubhik-theallrounder/vlm-robustness-lab](https://github.com/soubhik-theallrounder/vlm-robustness-lab).
Interactive version (runs CLIP in the browser): [soubhik-theallrounder.github.io/vlm-robustness-lab](https://soubhik-theallrounder.github.io/vlm-robustness-lab/).

Probe experiment: `emb.py` saves the embeddings, `nested.py` runs the probe with regularisation picked inside each training fold, `probe.py` gives the bootstrap intervals (`probe_bootstrap_C1000.json`) and `area.py` runs the pixel-area check. Results are in `probe_nested.json`.

Model: `Xenova/clip-vit-base-patch32`, int8 ONNX. Seeds 1–12, 32 scenes per task per seed, 384 scenes per cell, 28,800 predictions.

## Appendix A. Full accuracy tables

Accuracy % with 95% Wilson intervals, n = 384 per cell.

**Attribute (colour + shape):** clean 100.0 [99.0–100.0], chance 8.3

| Perturbation | sev 1 | sev 2 | sev 3 | sev 4 |
|---|---|---|---|---|
| Blur | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 98.4 [96.6–99.3] | 84.4 [80.4–87.7] |
| Noise | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 99.7 [98.5–100.0] | 100.0 [99.0–100.0] |
| Low light | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 86.7 [83.0–89.8] | 71.9 [67.2–76.1] |
| Low contrast | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 100.0 [99.0–100.0] | 95.3 [92.7–97.0] |
| Occlusion | 82.0 [77.9–85.5] | 68.2 [63.4–72.7] | 43.2 [38.4–48.2] | 37.0 [32.3–41.9] |
| Pixelate | 100.0 [99.0–100.0] | 97.9 [95.9–98.9] | 75.0 [70.4–79.1] | 34.1 [29.6–39.0] |

**Counting (1–4):** clean 39.8 [35.1–44.8], chance 25.0

| Perturbation | sev 1 | sev 2 | sev 3 | sev 4 |
|---|---|---|---|---|
| Blur | 44.8 [39.9–49.8] | 45.1 [40.1–50.1] | 49.0 [44.0–53.9] | 43.8 [38.9–48.7] |
| Noise | 44.3 [39.4–49.3] | 40.4 [35.6–45.3] | 39.3 [34.6–44.3] | 36.2 [31.5–41.1] |
| Low light | 45.1 [40.1–50.1] | 47.4 [42.5–52.4] | 39.1 [34.3–44.0] | 33.6 [29.1–38.5] |
| Low contrast | 44.8 [39.9–49.8] | 44.0 [39.1–49.0] | 42.2 [37.3–47.2] | 34.9 [30.3–39.8] |
| Occlusion | 33.9 [29.3–38.7] | 24.2 [20.2–28.7] | 23.2 [19.2–27.7] | 23.7 [19.7–28.2] |
| Pixelate | 49.5 [44.5–54.5] | 59.9 [54.9–64.7] | 58.9 [53.9–63.7] | 34.9 [30.3–39.8] |

**Spatial (left / right):** clean 47.9 [43.0–52.9], chance 50.0

| Perturbation | sev 1 | sev 2 | sev 3 | sev 4 |
|---|---|---|---|---|
| Blur | 49.5 [44.5–54.5] | 49.2 [44.3–54.2] | 52.1 [47.1–57.0] | 51.8 [46.8–56.8] |
| Noise | 50.3 [45.3–55.2] | 51.8 [46.8–56.8] | 49.2 [44.3–54.2] | 50.5 [45.5–55.5] |
| Low light | 49.5 [44.5–54.5] | 47.9 [43.0–52.9] | 52.1 [47.1–57.0] | 49.5 [44.5–54.5] |
| Low contrast | 49.5 [44.5–54.5] | 49.0 [44.0–53.9] | 49.7 [44.8–54.7] | 50.5 [45.5–55.5] |
| Occlusion | 48.7 [43.7–53.7] | 50.0 [45.0–55.0] | 49.0 [44.0–53.9] | 51.0 [46.1–56.0] |
| Pixelate | 48.4 [43.5–53.4] | 51.3 [46.3–56.3] | 51.0 [46.1–56.0] | 51.3 [46.3–56.3] |
