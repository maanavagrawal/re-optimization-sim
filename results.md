# Results

Latest diagnostic run:

```bash
.venv/bin/python run_experiment.py \
  --seed 2026 \
  --n-buyers 80 \
  --n-houses 220 \
  --sensitivity-buyers 35 \
  --sensitivity-houses 120 \
  --bootstrap-iterations 250 \
  --output-dir outputs/experiment
```

This is not a production-scale 2,000-buyer result yet. It is a calibrated diagnostic run through the full auction-measured pipeline.

## Headline

Best baseline by mean cumulative surplus: `bid_optimized` at about `8,285`.

`FULL_SYSTEM` mean cumulative surplus: about `-5,376`.

Paired improvement over best baseline: `-164.9%`.

Material-support criterion met: **False**.

Under the current calibration, the hypothesis is **not supported**. The FULL_SYSTEM strategy underperforms the experienced and bid-optimized baselines, with a large negative paired difference.

## What Failed

- FULL_SYSTEM does not clear the 15% improvement threshold.
- Its 95% CI overlaps or sits below baseline performance rather than clearly above it.
- Sensitivity sweeps do not show a stable region where FULL_SYSTEM beats the best baseline.
- The no-bid-optimization ablation outperforms FULL_SYSTEM in this run, which suggests the current surplus-maximizing bid/term construction is actively hurting rather than helping.

## Where To Look

- `outputs/experiment/headline_summary.csv`
- `outputs/experiment/headline_pairwise.csv`
- `outputs/experiment/ablation_pairwise.csv`
- `outputs/experiment/sensitivity.csv`
- `outputs/experiment/distribution_cumulative_surplus.png`

The current result is a useful failure: the simulation is capable of falsifying the hypothesis, and the next modeling step should be debugging whether FULL_SYSTEM is failing because the modeled strategy is bad, the calibration is too harsh, or the seller-fit objective is mis-specified.
