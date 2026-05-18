# Diagnostics Interpretation Rules

These rules are pre-registered before running Phase 2 diagnostics. Apply them
directly to the 80-buyer failing run without tuning calibration or searching for
cleaner sub-slices.

## Diagnostic A: Winner's Curse Test

IF A shows `curse_gap > 0` with a 95% CI excluding 0 AND B shows
`pre_contingency_surplus` is also negative, THEN primary cause = winner's curse.

Interpretation: FULL_SYSTEM is winning auctions by bidding against valuation
estimates that are too high for the houses it wins.

## Diagnostic B: Contingency Mispricing Test

IF A shows `curse_gap` near 0 AND B shows `pre_contingency_surplus` positive but
`realized_surplus` negative, THEN primary cause = contingency mispricing.

Interpretation: FULL_SYSTEM is not primarily overestimating buyer value, but its
waiver choices are destroying surplus after the auction.

CAVEAT: Because waivers are derived from a scalar `contingency_strength`,
Diagnostic B can only show that "contingencies are implicated in surplus
destruction." It cannot distinguish (a) optimizer would price them correctly if
given separate levers vs. (b) optimizer would mis-price them even with separate
levers. If B fires, the next step is to extend the Offer model to have
independent waiver flags, then re-diagnose. Do not propose contingency-math
fixes based on Diagnostic B alone.

## Combined A/B Failure

IF both A and B show problems, THEN both issues are present and A is larger.

Interpretation: valuation selection effects are the main failure mode, with
contingency losses adding further damage.

## Diagnostic C: Archetype Relevance Test

IF C shows mean cross-archetype bid difference < 1% of house price, THEN
archetype inference is overhead regardless of A/B results.

Interpretation: even perfect seller-archetype inference would not materially
change the bid the optimizer wants to submit.

## Inconclusive Diagnostics

IF none of A/B/C show a clear signal and the relevant 95% CIs span 0, THEN the
failure mode is unknown. Stop and report distributions for manual inspection.
Do not propose a fix.
