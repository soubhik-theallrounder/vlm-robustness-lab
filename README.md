# VLM Robustness Lab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25457537.svg)](https://doi.org/10.5281/zenodo.25457537)

An in-browser benchmark that stress-tests a CLIP vision-language model on procedurally generated scenes with **exact ground truth**, under six controlled image perturbations at five severities.

**Live demo:** see the GitHub Pages link in the repo sidebar.

## What it measures
| Task | Question | Chance |
|---|---|---|
| Attribute | Which of 12 (color × shape) combinations is shown? | 8.3% |
| Counting | How many identical shapes (1–4)? | 25% |
| Spatial | Is the shape on the left or right half? | 50% |

Perturbations: blur, additive noise, low light, low contrast, random occlusion, pixelation (severity 0–4).

## Results

A reference run is committed as `reference_results.json` and loads automatically on the
live page: **12 seeds x 32 scenes per task = 384 scenes per cell, 28,800 predictions**,
CLIP ViT-B/32 (int8 ONNX). Write-up: **[paper.pdf](paper.pdf)** ([markdown](paper.md)) · archived at [doi.org/10.5281/zenodo.25457537](https://doi.org/10.5281/zenodo.25457537).

Headline numbers:

| Task | Clean accuracy | Chance | Worst at severity 4 |
|---|---|---|---|
| Attribute (colour + shape) | 100.0% [99.0-100.0] | 8.3% | Pixelate 34.1% |
| Counting (1-4) | 39.8% [35.1-44.8] | 25% | Occlusion 23.7% (below chance) |
| Spatial (left/right) | 47.9% [43.0-52.9] | 50% | flat at chance throughout |

Three things the accuracy table above does not show, and the per-prediction records do:

- **Colour and shape fail separately.** At severity 4, 96.3% of low-light errors are
  colour-wrong-shape-right; 100% of blur and pixelation errors are shape-wrong-colour-right,
  with not one colour mistake across 384 scenes each.
- **Counting accuracy rises under pixelation without the model counting better.** 39.8% to
  59.9% at severity 2, while accuracy on three-object scenes *falls* from 28.3% to 22.6%.
  The corruption shifts the answer prior toward "4"; the near-uniform ground truth rewards it.
- **The spatial task is a prior, not a coin flip.** The model answers "left" for 88.3% of
  clean and 92.2% of perturbed scenes against a ground truth that is 51.8% left. On an
  unbalanced set the same model would score ~85%.

- **The image embedding knows more than the prompts show.** A linear probe on the same
  image embeddings reads the count right 91.7% of the time and left/right 91.4%, where
  prompt scoring gets 39.8% and 47.9%. The information is there; it's lost at the
  comparison with text prompts. (Section 3.4, added in v1.1.0.)

These capability limits are not new findings; see Section 1.1 of the paper for prior work.
The argument is about reporting format.

## Running many seeds

`headless/` holds a Python port of this benchmark with batched ONNX inference, roughly
65x faster than WebAssembly in a browser tab. Scene parameters come from the same PRNG
and are bit-identical. See [headless/README.md](headless/README.md).

## Design
- **Paired:** each scene is scored clean and under every perturbation, so gaps come from the degradation, not scene luck.
- **Reproducible:** scenes come from a seeded RNG; a seed reproduces a run. Results export as JSON.
- **Honest uncertainty:** 95% Wilson intervals on every cell.
- **Zero backend:** CLIP ViT-B/32 (8-bit ONNX) runs in WebAssembly through [transformers.js](https://github.com/huggingface/transformers.js). Nothing is uploaded.

## Limitations
Synthetic flat-color scenes are a probe, not a proxy for natural-image performance. One model (quantized). Safari lacks canvas `filter`, so a downscale blur is substituted.

## Extending
Edit `MODEL`, `LV` (severity ladders) or add tasks in `index.html`; the harness is ~300 lines.

MIT licensed.
