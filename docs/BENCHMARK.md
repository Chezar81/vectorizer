# Benchmarks

Pixel-wise comparison between a raster and a rasterized SVG is **one** signal.
It does not prove clean corners, correct topology, or editable paths.

## Run

```bash
source .venv/bin/activate
python scripts/benchmark.py
```

The script traces the synthetic fixtures with documented settings and writes
`benchmark_results/latest.json` plus a markdown table.

Compare Automatic mode against both image corpora with:

```bash
python scripts/quality_tune_bench.py \
  --src algorithm_improvement_pics/Cursor \
  --out benchmark_results/quality_tune/cursor
python scripts/quality_tune_bench.py \
  --src algorithm_improvement_pics/Perplexity \
  --out benchmark_results/quality_tune/perplexity
python scripts/quality_tune_bench.py \
  --src test_pictures \
  --out benchmark_results/quality_tune/test_pictures
```

After an algorithm change, rerun with `--after` and the same output directory.
The benchmark stores the traced SVGs and compares rasterized SVG output with
the original images using RMSE on white and black backgrounds, alpha RMSE,
path count, SVG size, and elapsed time. The black-background and alpha metrics
help expose transparency errors hidden by white compositing. Automatic
background removal can intentionally produce differences from the original.
RMSE comparisons render at up to 512 px on the longest side.
By default, tracing input is capped at 800 px on the longest side for a
practical full-corpus run; `--max-side 0` passes the original-sized input to
the tracer. Individual tracers may still downscale internally. Image analysis
uses the original input, and reports include both source and trace input sizes.
Use original-sized inputs for final checks: resizing can hide contour-fitting
failures.

## Recorded fields

- input name and settings
- wall time
- path count
- SVG byte size
- optional raster reconstruction RMSE if Qt SVG rendering is available

## Comparison to Vector Magic

There is **no** Vector Magic comparison dataset in this repository and no
parity claim.

## Optional Vectorizer.AI oracle

`scripts/oracle_vectorizer_ai.py` can call Vectorizer.AI **test mode** (free,
watermarked) and write local vs remote SVG + a markdown table under
`benchmark_results/oracle/`. It is a quality reference only — the desktop app
stays offline and does not use the API.

```bash
export VECTORIZER_API_ID=...
export VECTORIZER_API_SECRET=...
python scripts/oracle_vectorizer_ai.py
# or local-only scaffolding:
python scripts/oracle_vectorizer_ai.py --skip-remote
```
