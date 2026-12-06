# VLM Robustness Lab

An in-browser benchmark that stress-tests a CLIP vision-language model on procedurally generated scenes with **exact ground truth**, under six controlled image perturbations at five severities.

**Live demo:** see the GitHub Pages link in the repo sidebar.

## What it measures
| Task | Question | Chance |
|---|---|---|
| Attribute | Which of 12 (color × shape) combinations is shown? | 8.3% |
| Counting | How many identical shapes (1–4)? | 25% |
| Spatial | Is the shape on the left or right half? | 50% |

Perturbations: blur, additive noise, low light, low contrast, random occlusion, pixelation (severity 0–4).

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
