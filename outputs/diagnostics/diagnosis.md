# Diagnosis

This applies the pre-registered interpretation rules in `diagnostics_interpretation.md`.

## Primary Finding

Unknown or mixed failure mode under the pre-registered rules.

## Rule Checks

- Winner's curse: curse_gap mean=23786.44, 95% CI [10873.23, 37718.11].
- Pre-contingency surplus: mean=-2442.20, 95% CI [-10823.78, 4572.19].
- Contingency cost: mean=1643.83, 95% CI [245.77, 3534.27].
- Realized surplus: mean=-4086.02, 95% CI [-12270.32, 4062.49].
- Archetype bid difference: mean=0.975% of list price.

## Archetype Relevance

The <1% rule fires: archetype inference is overhead under this diagnostic run.

## Decomposition Residual

Residual exceeds 20% of the total deficit. Plausible remaining channels include signal-skill differences between FULL_SYSTEM and bid_optimized, nonlinear search/bid/term interactions, stop-on-first-win path dependence, seller softmax interactions with competitor offers, and valuation-estimate selection effects not captured by one-channel swaps.

## Contingency Caveat

Because waivers are derived from a scalar `contingency_strength`, Diagnostic B can only show that contingencies are implicated in surplus destruction. It cannot distinguish whether separate waiver levers would solve this from whether the optimizer would still mis-price those levers.

No code fixes are proposed in this phase.
