# Diagnostics Results

Run parameters: seed=2026, buyers=80, houses=220, bootstrap_iterations=500.

## Diagnostic A - Winner's Curse Test

| metric | mean | ci_low | ci_high | n |
| --- | --- | --- | --- | --- |
| curse_gap | 23786.4403 | 10873.2349 | 37718.1073 | 79 |
| bid_above_truth | 2442.1954 | -4190.5345 | 11066.8626 | 79 |
| bid_above_estimate | -21344.2449 | -32614.6272 | -12902.6248 | 79 |

## Diagnostic B - Contingency Mispricing Test

| metric | mean | ci_low | ci_high | n |
| --- | --- | --- | --- | --- |
| pre_contingency_surplus | -2442.1954 | -10823.7763 | 4572.1876 | 79 |
| contingency_cost | 1643.8251 | 245.7705 | 3534.2700 | 79 |
| realized_surplus | -4086.0205 | -12270.3174 | 4062.4871 | 79 |

### Waiver Frequencies And Conditional Costs

| waiver | fraction_of_wins_waived | mean_cost_conditional_on_waiver | n_waived_wins |
| --- | --- | --- | --- |
| inspection_waived | 0.2152 | 1453.0965 | 17 |
| appraisal_gap_waived | 0.2152 | 5862.1891 | 17 |
| financing_waived | 0.2152 | 323.6664 | 17 |

## Diagnostic C - Archetype Relevance Test

| metric | mean | ci_low | ci_high | n |
| --- | --- | --- | --- | --- |
| bid_pairwise_abs_diff | 5311.6198 | 4353.7662 | 6272.5035 | 121 |
| bid_pairwise_abs_diff_pct_list | 0.0098 | 0.0081 | 0.0118 | 121 |
| contingency_pairwise_abs_diff | 0.3758 | 0.3647 | 0.3840 | 121 |
| corr_archetype_variance_with_realized_surplus | 0.4934 |  |  | 9 |

## Decomposition: FULL_SYSTEM Deficit Versus bid_optimized

Positive `mean_gap_closed_by_swap` means the swap improves FULL_SYSTEM surplus and closes the deficit versus bid_optimized.

| channel | counterfactual_strategy | mean_full_system_counterfactual_surplus | mean_gap_closed_by_swap | ci_low | ci_high | share_of_total_deficit | n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Total deficit: bid_optimized - FULL_SYSTEM | bid_optimized | 4756.6386 | 8791.5839 | 3954.7010 | 15030.3087 | 1.0000 | 80 |
| Search/winnability filter | full_search_bid_optimized | -6740.3308 | -2705.3855 | -5488.2702 | -430.0709 | -0.3077 | 80 |
| Bid level | full_bid_level_bid_optimized | -136.5730 | 3898.3723 | 2358.8384 | 5648.7842 | 0.4434 | 80 |
| Contingency choices | full_contingency_bid_optimized | 1504.0290 | 5538.9743 | 731.6439 | 11183.9813 | 0.6300 | 80 |
| Inference-driven term variation | full_oracle_offer | -8127.7327 | -4092.7874 | -10308.7693 | 852.7220 | -0.4655 | 80 |
| Residual / interactions | not_directly_swapped |  | 6152.4102 |  |  | 0.6998 | 80 |

## Structured Outputs

- offer_log: `outputs/diagnostics/full_system_offer_log.csv`
- event_log: `outputs/diagnostics/diagnostic_offer_events.csv`
- buyer_metrics: `outputs/diagnostics/diagnostic_buyer_metrics.csv`
- archetype_relevance: `outputs/diagnostics/archetype_relevance.csv`
