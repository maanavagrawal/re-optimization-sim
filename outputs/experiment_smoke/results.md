# Results

This is a simulation diagnostic run, not yet a final production-scale estimate.

Configuration:
- Buyers: 6
- Houses: 30
- Bootstrap iterations: 30

## Headline

Best baseline by mean cumulative surplus: `experienced` at 30941.
`FULL_SYSTEM` mean cumulative surplus: 18150.
Paired improvement over best baseline: -41.3%.

Material-support criterion met in this run: **False**.

The strict hypothesis requires at least 15% mean improvement and non-overlapping 95% CIs. This run should be treated as falsifying or unsupported if the criterion above is false.

## Ablations

FULL_SYSTEM minus degraded signal: 1538 (10.5%).

Use `ablation_pairwise.csv` to inspect which components are carrying the effect. If `full_no_winnability`, `full_no_bayes`, or `full_no_bid_opt` is indistinguishable from full system, that component is not earning its place under this calibration.

## Sensitivity

Sensitivity results are in `sensitivity.csv` and `sensitivity_*.png`. These runs use smaller sample sizes by default, so they are directional checks, not final proof.

## Files

- `headline_summary.csv`
- `headline_pairwise.csv`
- `ablation_summary.csv`
- `ablation_pairwise.csv`
- `sensitivity.csv`
- `distribution_cumulative_surplus.png`
