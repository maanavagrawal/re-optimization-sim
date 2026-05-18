# Results

This is a simulation diagnostic run, not yet a final production-scale estimate.

Configuration:
- Buyers: 80
- Houses: 220
- Bootstrap iterations: 250

## Headline

Best baseline by mean cumulative surplus: `bid_optimized` at 8285.
`FULL_SYSTEM` mean cumulative surplus: -5376.
Paired improvement over best baseline: -164.9%.

Material-support criterion met in this run: **False**.

The strict hypothesis requires at least 15% mean improvement and non-overlapping 95% CIs. This run should be treated as falsifying or unsupported if the criterion above is false.

## Ablations

FULL_SYSTEM minus degraded signal: 791 (37.8%).

FULL_SYSTEM minus no-bid-optimization ablation: -9243 (-116.4%).

Ablations are a separate paired comparison on the same market/buyer seed where possible. Use `ablation_pairwise.csv` to inspect which components are carrying the effect. If `full_no_winnability`, `full_no_bayes`, or `full_no_bid_opt` is indistinguishable from full system, that component is not earning its place under this calibration.

## Sensitivity

Sensitivity results are in `sensitivity.csv` and `sensitivity_*.png`. These runs use smaller sample sizes by default, so they are directional checks, not final proof.

## Files

- `headline_summary.csv`
- `headline_pairwise.csv`
- `ablation_summary.csv`
- `ablation_pairwise.csv`
- `sensitivity.csv`
- `distribution_cumulative_surplus.png`
