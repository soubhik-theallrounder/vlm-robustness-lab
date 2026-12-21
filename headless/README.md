# Headless harness

A Python port of the in-browser benchmark in `../index.html`, for running many
seeds. Scene parameters come from the same PRNG as the page (verified
bit-identical), so a seed produces the same scenes, shapes are rasterised with
cairo rather than HTML canvas, so anti-aliased edges differ slightly, and the
blur uses replicate border padding.

Batched ONNX inference on CPU runs about 65x faster than WebAssembly in a
browser tab, which is what makes a twelve-seed run practical.

## Run

```
pip install onnxruntime numpy opencv-python-headless pycairo tokenizers matplotlib
gcc -O3 -march=native -shared -fPIC -o libprng.so prng.c -lm

# model weights (int8 ONNX)
mkdir -p m/onnx && cd m
B=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main
for f in config.json tokenizer.json tokenizer_config.json preprocessor_config.json
do
  curl -sLO $B/$f
done
curl -sL -o onnx/vision_model_quantized.onnx $B/onnx/vision_model_quantized.onnx
curl -sL -o onnx/text_model_quantized.onnx   $B/onnx/text_model_quantized.onnx
cd ..

python3 run.py 32 1 2 3 4 5 6 7 8 9 10 11 12   # ~17 min on 2 cores
python3 analyse.py                              # pooled tables -> pooled.json
python3 figs.py                                 # figures
```

`run.py` writes `results_seed<N>.json` per seed, including a `preds` array with
one record per prediction (task, perturbation, severity, predicted label, and
the scene's true colour, shape, count and side). The error decompositions in the
paper all come from that array.

## Files

| File | Purpose |
|---|---|
| `prng.c` | mulberry32 PRNG + Box-Muller, ported from the page's JS |
| `harness.py` | scene generation, rasterisation, perturbations |
| `run.py` | CLIP inference, per-seed runs |
| `analyse.py` | pools seeds, Wilson intervals, printed tables |
| `figs.py` | the paper's four figures |

## Linear probe (paper Section 3.4)

```
python3 emb.py 32 1 2 3 4 5 6 7 8 9 10 11 12   # image embeddings -> emb_seed<N>.npz (~2 min per seed)
python3 nested.py                               # probe, C chosen inside each training fold -> probe_nested.json
python3 probe.py 1000                           # fixed-C run with bootstrap intervals over scenes
python3 area.py                                 # pixel-area-only baseline for counting
python3 fig5.py                                 # Figure 5
```

The embedding files are about 5 MB each and aren't committed, `emb.py` rebuilds them.
