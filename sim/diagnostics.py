"""Diagnostic instrumentation for FULL_SYSTEM offer behavior.

This module is intentionally observational: it defines the per-offer log
contract and helpers for building structured records without changing strategy
logic, signal generation, or calibration. The current offer model has one
``contingency_strength`` scalar rather than explicit inspection/appraisal/
financing waiver switches, so the logged waiver vector is a documented
diagnostic derivation from that scalar.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sim.analysis import bootstrap_mean_ci, calibrated_experiment_config
from sim.auction import AuctionResult, FirstPriceSealedBidAuction
from sim.buyers import Buyer, generate_buyers
from sim.market import House, generate_market
from sim.run import (
    BUYER_OFFER_PREFIX,
    SimulationConfig,
    _rng_streams,
    _shared_valuation_estimates,
    generate_competitor_offers,
)
from sim.search import ListingView
from sim.sellers import Offer, SellerArchetype
from sim.signals import ListingAgentSignal, observe_listing_signal
from sim.strategies import (
    BidOptimizedStrategy,
    BuyerAgentStrategy,
    DecisionContext,
    ExperiencedStrategy,
    FullSystemStrategy,
    NaiveStrategy,
    StrategyConfig,
    StrategyDecision,
    StrategyName,
    _full_system_win_probability,
)


POSTERIOR_COLUMNS: dict[SellerArchetype, str] = {
    SellerArchetype.PRICE_MAX: "posterior_price_max",
    SellerArchetype.SPEED: "posterior_speed",
    SellerArchetype.CERTAINTY: "posterior_certainty",
    SellerArchetype.EMOTIONAL: "posterior_emotional",
    SellerArchetype.DISTRESSED: "posterior_distressed",
}


@dataclass(frozen=True)
class SchemaColumn:
    """One column in the structured offer diagnostic log."""

    column: str
    dtype: str
    description: str


FULL_SYSTEM_OFFER_LOG_SCHEMA: tuple[SchemaColumn, ...] = (
    SchemaColumn("buyer_id", "string", "Focal buyer identifier."),
    SchemaColumn("house_id", "int64", "Listing identifier for the house offered on."),
    SchemaColumn("simulation_seed", "int64", "Top-level simulation seed for reproducibility."),
    SchemaColumn(
        "strategy",
        "string",
        "Strategy that emitted the offer; Phase 1 instrumentation expects full_system.",
    ),
    SchemaColumn(
        "true_seller_archetype",
        "string",
        "Ground-truth seller archetype from the simulator, unavailable to the strategy.",
    ),
    SchemaColumn(
        "observed_seller_archetype",
        "string",
        "Noisy listing-agent archetype signal observed by the strategy.",
    ),
    SchemaColumn("signal_skill", "float64", "Effective listing-agent signal skill used."),
    SchemaColumn(
        "posterior_price_max",
        "float64",
        "Posterior probability assigned to price_max seller archetype.",
    ),
    SchemaColumn(
        "posterior_speed",
        "float64",
        "Posterior probability assigned to speed seller archetype.",
    ),
    SchemaColumn(
        "posterior_certainty",
        "float64",
        "Posterior probability assigned to certainty seller archetype.",
    ),
    SchemaColumn(
        "posterior_emotional",
        "float64",
        "Posterior probability assigned to emotional seller archetype.",
    ),
    SchemaColumn(
        "posterior_distressed",
        "float64",
        "Posterior probability assigned to distressed seller archetype.",
    ),
    SchemaColumn(
        "true_n_competitors",
        "int64",
        "Ground-truth number of competing buyer interests for the house.",
    ),
    SchemaColumn(
        "inferred_n_competitors",
        "int64",
        "Noisy listing-agent competitor estimate observed by the strategy.",
    ),
    SchemaColumn(
        "estimated_price_floor",
        "float64",
        "Noisy upward-biased listing-agent estimate of seller price floor.",
    ),
    SchemaColumn(
        "v_hat",
        "float64",
        "Buyer's estimated private valuation at offer time.",
    ),
    SchemaColumn(
        "v_true",
        "float64",
        "Buyer's latent true private valuation known only to the simulator.",
    ),
    SchemaColumn("bid_price", "float64", "Submitted first-price sealed bid."),
    SchemaColumn(
        "bid_price_oracle",
        "float64",
        "Counterfactual bid from the same optimizer with true archetype and true n_competitors.",
    ),
    SchemaColumn(
        "expected_surplus_oracle",
        "float64",
        "Optimizer's expected surplus calculation for the oracle counterfactual offer.",
    ),
    SchemaColumn(
        "oracle_won",
        "bool",
        "Whether the oracle counterfactual offer won the same auction.",
    ),
    SchemaColumn(
        "oracle_price_paid",
        "float64 nullable",
        "Realized price paid by the oracle offer if it won; null for losses.",
    ),
    SchemaColumn(
        "oracle_realized_contingency_cost",
        "float64 nullable",
        "Total post-close contingency cost for the oracle offer if it won.",
    ),
    SchemaColumn(
        "oracle_realized_surplus",
        "float64 nullable",
        "If oracle won, v_true - (oracle_price_paid + oracle_realized_contingency_cost).",
    ),
    SchemaColumn("close_days", "int64", "Proposed close timeline in days."),
    SchemaColumn(
        "close_probability",
        "float64",
        "Modeled probability that the offer closes successfully.",
    ),
    SchemaColumn(
        "contingency_strength",
        "float64",
        "Current scalar contingency term; lower values imply more aggressive waivers.",
    ),
    SchemaColumn(
        "inspection_waived",
        "bool",
        "Derived waiver flag from contingency_strength under diagnostics_v1 thresholds.",
    ),
    SchemaColumn(
        "appraisal_gap_waived",
        "bool",
        "Derived waiver flag from contingency_strength under diagnostics_v1 thresholds.",
    ),
    SchemaColumn(
        "financing_waived",
        "bool",
        "Derived waiver flag from contingency_strength under diagnostics_v1 thresholds.",
    ),
    SchemaColumn(
        "contingency_vector_source",
        "string",
        "Documents whether waiver flags came from explicit terms or a diagnostic derivation.",
    ),
    SchemaColumn(
        "letter_quality",
        "float64",
        "Buyer-letter quality submitted with the offer.",
    ),
    SchemaColumn(
        "estimated_win_probability",
        "float64",
        "Strategy's estimated win probability for the submitted offer.",
    ),
    SchemaColumn(
        "expected_surplus",
        "float64",
        "Strategy's expected surplus for the submitted offer.",
    ),
    SchemaColumn("won", "bool", "Whether the focal buyer won the auction."),
    SchemaColumn(
        "price_paid",
        "float64 nullable",
        "Realized price paid if won; null for losses.",
    ),
    SchemaColumn(
        "repair_cost",
        "float64 nullable",
        "Post-close repair cost realization from waived inspection if won.",
    ),
    SchemaColumn(
        "appraisal_gap_cost",
        "float64 nullable",
        "Post-close appraisal-gap cost realization from waived appraisal if won.",
    ),
    SchemaColumn(
        "financing_fallthrough_cost",
        "float64 nullable",
        "Post-close financing fall-through cost realization if won.",
    ),
    SchemaColumn(
        "total_contingency_cost",
        "float64 nullable",
        "Sum of post-close contingency cost realizations if won.",
    ),
    SchemaColumn(
        "realized_surplus",
        "float64 nullable",
        "If won, v_true - (price_paid + total_contingency_cost); null for losses.",
    ),
)


@dataclass(frozen=True)
class ContingencyVector:
    """Diagnostic waiver vector derived from the current scalar offer term."""

    inspection_waived: bool
    appraisal_gap_waived: bool
    financing_waived: bool
    source: str = "derived_from_contingency_strength_diagnostics_v1"


@dataclass(frozen=True)
class ContingencyCostRealization:
    """Post-close cost realizations caused by accepted waiver risk."""

    repair_cost: float = 0.0
    appraisal_gap_cost: float = 0.0
    financing_fallthrough_cost: float = 0.0

    @property
    def total(self) -> float:
        return float(
            self.repair_cost + self.appraisal_gap_cost + self.financing_fallthrough_cost
        )


@dataclass(frozen=True)
class OracleOfferCounterfactual:
    """Offer chosen when FULL_SYSTEM receives perfect seller-inference inputs."""

    offer: Offer
    bid_price_oracle: float
    expected_surplus_oracle: float


@dataclass(frozen=True)
class OracleAuctionOutcome:
    """Realized same-auction outcome for the oracle counterfactual offer."""

    oracle_won: bool
    oracle_price_paid: float | None
    oracle_realized_contingency_cost: float | None
    oracle_realized_surplus: float | None


@dataclass(frozen=True)
class PairedOfferCounterfactual:
    """Real FULL_SYSTEM decision and oracle offer from identical RNG state."""

    real_decision: StrategyDecision
    real_posterior: Mapping[SellerArchetype, float]
    oracle_counterfactual: OracleOfferCounterfactual


@dataclass(frozen=True)
class PairedAuctionCounterfactual:
    """Real and oracle auction draws from identical RNG state."""

    real_result: AuctionResult
    oracle_result: AuctionResult
    oracle_outcome: OracleAuctionOutcome


@dataclass(frozen=True)
class FullSystemOfferLogRecord:
    """One structured diagnostic row for a submitted FULL_SYSTEM offer."""

    buyer_id: str
    house_id: int
    simulation_seed: int
    strategy: str
    true_seller_archetype: str
    observed_seller_archetype: str
    signal_skill: float
    posterior_price_max: float
    posterior_speed: float
    posterior_certainty: float
    posterior_emotional: float
    posterior_distressed: float
    true_n_competitors: int
    inferred_n_competitors: int
    estimated_price_floor: float
    v_hat: float
    v_true: float
    bid_price: float
    bid_price_oracle: float
    expected_surplus_oracle: float
    oracle_won: bool
    oracle_price_paid: float | None
    oracle_realized_contingency_cost: float | None
    oracle_realized_surplus: float | None
    close_days: int
    close_probability: float
    contingency_strength: float
    inspection_waived: bool
    appraisal_gap_waived: bool
    financing_waived: bool
    contingency_vector_source: str
    letter_quality: float
    estimated_win_probability: float
    expected_surplus: float
    won: bool
    price_paid: float | None
    repair_cost: float | None
    appraisal_gap_cost: float | None
    financing_fallthrough_cost: float | None
    total_contingency_cost: float | None
    realized_surplus: float | None


def schema_frame() -> pd.DataFrame:
    """Return the Phase 1 offer-log schema as a DataFrame."""

    return pd.DataFrame([asdict(column) for column in FULL_SYSTEM_OFFER_LOG_SCHEMA])


def schema_markdown() -> str:
    """Return a markdown table for the Phase 1 offer-log schema."""

    headers = ("column", "dtype", "description")
    rows = [
        (
            column.column,
            column.dtype,
            column.description.replace("|", "\\|"),
        )
        for column in FULL_SYSTEM_OFFER_LOG_SCHEMA
    ]
    table = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    table.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(table)


def posterior_to_columns(
    posterior: Mapping[SellerArchetype, float],
) -> dict[str, float]:
    """Convert a seller-archetype posterior into stable log columns."""

    columns = {}
    for archetype, column in POSTERIOR_COLUMNS.items():
        columns[column] = float(posterior.get(archetype, 0.0))
    return columns


def derive_contingency_vector(offer: Offer) -> ContingencyVector:
    """Map the current scalar contingency term into diagnostic waiver flags.

    The simulator does not yet expose explicit inspection/appraisal/financing
    waiver terms. These thresholds preserve the ordering encoded by
    contingency_strength: lower values mean the offer carries more waiver risk.
    """

    return ContingencyVector(
        inspection_waived=offer.contingency_strength < 0.90,
        appraisal_gap_waived=offer.contingency_strength < 0.65,
        financing_waived=offer.contingency_strength < 0.45,
    )


def clone_rng_at_current_state(rng: np.random.Generator) -> np.random.Generator:
    """Return an independent Generator with the same bit-generator state."""

    bit_generator = type(rng.bit_generator)()
    bit_generator.state = deepcopy(rng.bit_generator.state)
    return np.random.Generator(bit_generator)


class _OracleInferenceFullSystemStrategy(FullSystemStrategy):
    """Diagnostics-only wrapper that keeps FULL_SYSTEM optimizer logic intact."""

    def __init__(
        self,
        posterior: Mapping[SellerArchetype, float],
        source: FullSystemStrategy,
    ) -> None:
        super().__init__(source.config)
        self._posterior = dict(posterior)

    def posterior(self, context: DecisionContext) -> Mapping[SellerArchetype, float]:
        return self._posterior


def compute_real_and_oracle_offer_pair(
    *,
    source_strategy: FullSystemStrategy,
    context: DecisionContext,
    house: House,
    rng: np.random.Generator,
) -> PairedOfferCounterfactual:
    """Construct real and oracle FULL_SYSTEM offers from identical RNG state.

    This helper is the diagnostic-safe replacement for calling
    ``source_strategy.make_offer(context, rng)`` and then computing an oracle
    offer afterward. It clones ``rng`` before the real branch consumes anything;
    the real branch advances the caller-owned generator, while the oracle branch
    starts from the saved state.
    """

    oracle_rng = clone_rng_at_current_state(rng)
    real_posterior = source_strategy.posterior(context)
    real_offer = source_strategy.make_offer(context, rng)
    real_win_probability = _full_system_win_probability(
        context=context,
        offer=real_offer,
        posterior=real_posterior,
        config=source_strategy.config,
    )
    real_expected_surplus = (
        context.estimated_private_value - real_offer.price
    ) * real_win_probability
    real_decision = StrategyDecision(
        strategy=source_strategy.name,
        should_offer=True,
        offer=real_offer,
        estimated_win_probability=float(real_win_probability),
        expected_surplus=float(real_expected_surplus),
        reason="posterior_expected_surplus_optimized",
    )
    oracle_counterfactual = compute_oracle_offer_counterfactual(
        source_strategy=source_strategy,
        context=context,
        house=house,
        rng=oracle_rng,
    )
    return PairedOfferCounterfactual(
        real_decision=real_decision,
        real_posterior=real_posterior,
        oracle_counterfactual=oracle_counterfactual,
    )


def compute_oracle_offer_counterfactual(
    *,
    source_strategy: FullSystemStrategy,
    context: DecisionContext,
    house: House,
    rng: np.random.Generator,
) -> OracleOfferCounterfactual:
    """Run FULL_SYSTEM's optimizer with perfect seller-inference inputs.

    This counterfactual intentionally changes only the seller archetype
    posterior and competitor-count estimate. It keeps the buyer's V_hat, budget,
    noisy price-floor estimate, search config, and optimizer config unchanged.
    Callers should pass an RNG cloned from the pre-real-offer state; use
    ``compute_real_and_oracle_offer_pair`` to enforce that invariant.
    """

    true_posterior = {
        archetype: 1.0 if archetype == house.seller.archetype else 0.0
        for archetype in SellerArchetype
    }
    oracle_signal = replace(
        context.signal,
        observed_archetype=house.seller.archetype,
        estimated_n_competitors=house.n_competitors,
    )
    oracle_context = replace(context, signal=oracle_signal)
    oracle_strategy = _OracleInferenceFullSystemStrategy(true_posterior, source_strategy)
    oracle_offer = oracle_strategy.make_offer(oracle_context, rng)
    oracle_win_probability = _full_system_win_probability(
        context=oracle_context,
        offer=oracle_offer,
        posterior=true_posterior,
        config=source_strategy.config,
    )
    expected_surplus_oracle = (
        oracle_context.estimated_private_value - oracle_offer.price
    ) * oracle_win_probability
    return OracleOfferCounterfactual(
        offer=oracle_offer,
        bid_price_oracle=float(oracle_offer.price),
        expected_surplus_oracle=float(expected_surplus_oracle),
    )


def run_paired_real_and_oracle_auctions(
    *,
    auction: FirstPriceSealedBidAuction,
    house: House,
    real_offer: Offer,
    oracle_offer: Offer,
    competitor_offers: Sequence[Offer],
    auction_rng: np.random.Generator,
    v_true: float,
    oracle_contingency_costs: ContingencyCostRealization | None,
) -> PairedAuctionCounterfactual:
    """Run real and oracle offers through same-auction stochasticity.

    The real branch advances the caller-owned auction RNG. The oracle branch
    starts from the exact pre-real-auction RNG state, faces the same seller and
    competitors, and differs only in the focal buyer's submitted offer.
    """

    oracle_auction_rng = clone_rng_at_current_state(auction_rng)
    real_offers = [real_offer, *competitor_offers]
    real_result = auction.run(house.seller, real_offers, auction_rng)

    oracle_offer_for_auction = replace(oracle_offer, buyer_id=real_offer.buyer_id)
    oracle_offers = [oracle_offer_for_auction, *competitor_offers]
    oracle_result = auction.run(house.seller, oracle_offers, oracle_auction_rng)
    oracle_won = (
        oracle_result.winner is not None
        and oracle_result.winner.buyer_id == oracle_offer_for_auction.buyer_id
    )

    if oracle_won:
        if oracle_contingency_costs is None:
            raise ValueError("oracle_contingency_costs are required when oracle wins")
        oracle_price_paid = float(oracle_offer_for_auction.price)
        oracle_realized_contingency_cost = oracle_contingency_costs.total
        oracle_realized_surplus = float(
            v_true - (oracle_price_paid + oracle_realized_contingency_cost)
        )
    else:
        oracle_price_paid = None
        oracle_realized_contingency_cost = None
        oracle_realized_surplus = None

    return PairedAuctionCounterfactual(
        real_result=real_result,
        oracle_result=oracle_result,
        oracle_outcome=OracleAuctionOutcome(
            oracle_won=oracle_won,
            oracle_price_paid=oracle_price_paid,
            oracle_realized_contingency_cost=oracle_realized_contingency_cost,
            oracle_realized_surplus=oracle_realized_surplus,
        ),
    )


def build_full_system_offer_log_record(
    *,
    simulation_seed: int,
    context: DecisionContext,
    house: House,
    posterior: Mapping[SellerArchetype, float],
    decision: StrategyDecision,
    v_true: float,
    oracle_counterfactual: OracleOfferCounterfactual,
    oracle_outcome: OracleAuctionOutcome,
    won: bool,
    price_paid: float | None,
    contingency_costs: ContingencyCostRealization | None,
) -> FullSystemOfferLogRecord:
    """Build one structured log row for a submitted FULL_SYSTEM offer.

    Cost fields are required for wins so a diagnostic run cannot silently treat
    missing post-close costs as zero. For losses, realized outcome fields are
    left null.
    """

    if decision.strategy != StrategyName.FULL_SYSTEM:
        raise ValueError("FULL_SYSTEM diagnostics received a non-FULL_SYSTEM decision")
    if not decision.should_offer or decision.offer is None:
        raise ValueError("FULL_SYSTEM diagnostics require a submitted offer")
    if context.signal.house_id != house.house_id:
        raise ValueError("context signal and house must refer to the same listing")

    if won:
        if price_paid is None:
            raise ValueError("price_paid is required for won offers")
        if contingency_costs is None:
            raise ValueError("contingency_costs are required for won offers")
        total_contingency_cost: float | None = contingency_costs.total
        realized_surplus: float | None = float(v_true - (price_paid + total_contingency_cost))
        repair_cost: float | None = float(contingency_costs.repair_cost)
        appraisal_gap_cost: float | None = float(contingency_costs.appraisal_gap_cost)
        financing_fallthrough_cost: float | None = float(
            contingency_costs.financing_fallthrough_cost
        )
    else:
        price_paid = None
        total_contingency_cost = None
        realized_surplus = None
        repair_cost = None
        appraisal_gap_cost = None
        financing_fallthrough_cost = None

    offer = decision.offer
    contingency_vector = derive_contingency_vector(offer)
    posterior_columns = posterior_to_columns(posterior)

    return FullSystemOfferLogRecord(
        buyer_id=str(context.buyer.buyer_id),
        house_id=house.house_id,
        simulation_seed=int(simulation_seed),
        strategy=decision.strategy.value,
        true_seller_archetype=house.seller.archetype.value,
        observed_seller_archetype=context.signal.observed_archetype.value,
        signal_skill=float(context.signal.skill),
        posterior_price_max=posterior_columns["posterior_price_max"],
        posterior_speed=posterior_columns["posterior_speed"],
        posterior_certainty=posterior_columns["posterior_certainty"],
        posterior_emotional=posterior_columns["posterior_emotional"],
        posterior_distressed=posterior_columns["posterior_distressed"],
        true_n_competitors=int(house.n_competitors),
        inferred_n_competitors=int(context.signal.estimated_n_competitors),
        estimated_price_floor=float(context.signal.estimated_price_floor),
        v_hat=float(context.estimated_private_value),
        v_true=float(v_true),
        bid_price=float(offer.price),
        bid_price_oracle=float(oracle_counterfactual.bid_price_oracle),
        expected_surplus_oracle=float(oracle_counterfactual.expected_surplus_oracle),
        oracle_won=bool(oracle_outcome.oracle_won),
        oracle_price_paid=oracle_outcome.oracle_price_paid,
        oracle_realized_contingency_cost=oracle_outcome.oracle_realized_contingency_cost,
        oracle_realized_surplus=oracle_outcome.oracle_realized_surplus,
        close_days=int(offer.close_days),
        close_probability=float(offer.close_probability),
        contingency_strength=float(offer.contingency_strength),
        inspection_waived=contingency_vector.inspection_waived,
        appraisal_gap_waived=contingency_vector.appraisal_gap_waived,
        financing_waived=contingency_vector.financing_waived,
        contingency_vector_source=contingency_vector.source,
        letter_quality=float(offer.letter_quality),
        estimated_win_probability=float(decision.estimated_win_probability),
        expected_surplus=float(decision.expected_surplus),
        won=bool(won),
        price_paid=None if price_paid is None else float(price_paid),
        repair_cost=repair_cost,
        appraisal_gap_cost=appraisal_gap_cost,
        financing_fallthrough_cost=financing_fallthrough_cost,
        total_contingency_cost=total_contingency_cost,
        realized_surplus=realized_surplus,
    )


def records_to_frame(
    records: Iterable[FullSystemOfferLogRecord],
) -> pd.DataFrame:
    """Convert structured offer records to a schema-ordered DataFrame."""

    rows = [asdict(record) for record in records]
    columns = [column.column for column in FULL_SYSTEM_OFFER_LOG_SCHEMA]
    return pd.DataFrame(rows, columns=columns)


def write_offer_log(
    records: Iterable[FullSystemOfferLogRecord],
    output_path: str | Path,
) -> Path:
    """Write a structured FULL_SYSTEM offer log as CSV or parquet."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = records_to_frame(records)

    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    elif path.suffix in {"", ".csv"}:
        if path.suffix == "":
            path = path.with_suffix(".csv")
        frame.to_csv(path, index=False)
    else:
        raise ValueError("diagnostic offer logs must be written as .csv or .parquet")

    return path


class FullSystemOfferLogger:
    """In-memory collector for FULL_SYSTEM offer diagnostics."""

    def __init__(self, expected_signal_skill: float = 0.85, tolerance: float = 1e-12) -> None:
        self.expected_signal_skill = expected_signal_skill
        self.tolerance = tolerance
        self._observed_signal_skill: float | None = None
        self._records: list[FullSystemOfferLogRecord] = []

    @property
    def records(self) -> tuple[FullSystemOfferLogRecord, ...]:
        return tuple(self._records)

    def append(self, record: FullSystemOfferLogRecord) -> None:
        if abs(record.signal_skill - self.expected_signal_skill) > self.tolerance:
            raise AssertionError(
                "FULL_SYSTEM diagnostic logger expected signal_skill="
                f"{self.expected_signal_skill}, got {record.signal_skill}"
            )
        if self._observed_signal_skill is None:
            self._observed_signal_skill = record.signal_skill
        elif abs(record.signal_skill - self._observed_signal_skill) > self.tolerance:
            raise AssertionError(
                "FULL_SYSTEM signal_skill varied within one diagnostic run: "
                f"{self._observed_signal_skill} then {record.signal_skill}"
            )
        self._records.append(record)

    def append_from_decision(
        self,
        *,
        simulation_seed: int,
        context: DecisionContext,
        house: House,
        posterior: Mapping[SellerArchetype, float],
        decision: StrategyDecision,
        v_true: float,
        oracle_counterfactual: OracleOfferCounterfactual,
        oracle_outcome: OracleAuctionOutcome,
        won: bool,
        price_paid: float | None,
        contingency_costs: ContingencyCostRealization | None,
    ) -> FullSystemOfferLogRecord:
        record = build_full_system_offer_log_record(
            simulation_seed=simulation_seed,
            context=context,
            house=house,
            posterior=posterior,
            decision=decision,
            v_true=v_true,
            oracle_counterfactual=oracle_counterfactual,
            oracle_outcome=oracle_outcome,
            won=won,
            price_paid=price_paid,
            contingency_costs=contingency_costs,
        )
        self.append(record)
        return record

    def to_frame(self) -> pd.DataFrame:
        return records_to_frame(self._records)

    def write(self, output_path: str | Path) -> Path:
        return write_offer_log(self._records, output_path)


@dataclass(frozen=True)
class DiagnosticsRunConfig:
    """Configuration for the diagnosis-only replay."""

    seed: int = 2026
    n_buyers: int = 80
    n_houses: int = 220
    bootstrap_iterations: int = 500
    output_dir: str | Path = "outputs/diagnostics"
    strategy_config: StrategyConfig = StrategyConfig(bid_grid_size=25, full_system_grid_size=15)


@dataclass(frozen=True)
class DiagnosticArtifacts:
    """Paths and summary frames produced by a diagnostic run."""

    output_dir: Path
    offer_log_csv: Path
    event_log_csv: Path
    buyer_metrics_csv: Path
    diagnostics_results_md: Path
    diagnosis_md: Path
    decomposition_csv: Path
    plots: dict[str, Path]
    diagnostics_results: dict[str, pd.DataFrame]
    decomposition: pd.DataFrame


@dataclass(frozen=True)
class VariantDecision:
    """One offer/no-offer decision for a diagnostic strategy variant."""

    should_offer: bool
    offer: Offer | None
    estimated_win_probability: float
    expected_surplus: float
    reason: str
    posterior: Mapping[SellerArchetype, float] | None = None
    oracle_counterfactual: OracleOfferCounterfactual | None = None


@dataclass(frozen=True)
class ArchetypeRelevanceRecord:
    """How much optimal offers vary across hypothetical seller archetypes."""

    buyer_id: int
    house_id: int
    realized_surplus: float
    bid_pairwise_abs_diff: float
    bid_pairwise_abs_diff_pct_list: float
    contingency_pairwise_abs_diff: float
    archetype_variance_score: float


DEFAULT_DIAGNOSTIC_VARIANTS = (
    "naive",
    "experienced",
    "bid_optimized",
    "full_system",
    "full_search_bid_optimized",
    "full_bid_level_bid_optimized",
    "full_contingency_bid_optimized",
    "full_oracle_offer",
)


DECOMPOSITION_CHANNELS = {
    "full_search_bid_optimized": "Search/winnability filter",
    "full_bid_level_bid_optimized": "Bid level",
    "full_contingency_bid_optimized": "Contingency choices",
    "full_oracle_offer": "Inference-driven term variation",
}


def run_diagnostics(
    config: DiagnosticsRunConfig | None = None,
) -> DiagnosticArtifacts:
    """Run the pre-registered Phase 2/4 diagnostics and write artifacts."""

    config = config or DiagnosticsRunConfig()
    output_dir = Path(config.output_dir)
    plots_dir = output_dir / "diagnostics_plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    simulation_config = calibrated_experiment_config(
        seed=config.seed,
        n_buyers=config.n_buyers,
        n_houses=config.n_houses,
    )
    market_rng, buyer_rng, valuation_rng, competitor_rng, *_ = _rng_streams(config.seed)
    houses = generate_market(simulation_config.resolved_market_config(), rng=market_rng)
    buyers = generate_buyers(simulation_config.resolved_buyer_config(), rng=buyer_rng)
    competitor_offers = {
        house.house_id: generate_competitor_offers(
            house,
            competitor_rng,
            sale_to_list_mean=simulation_config.competitor_sale_to_list_mean,
            sale_to_list_sigma=simulation_config.competitor_sale_to_list_sigma,
        )
        for house in houses
    }
    valuation_estimates = _shared_valuation_estimates(buyers, houses, valuation_rng)
    bid_optimized_skill_by_buyer = _skill_by_buyer_for_strategy(
        buyers,
        BidOptimizedStrategy(config.strategy_config),
        config.seed,
        strategy_index=2,
    )

    offer_logger = FullSystemOfferLogger()
    metrics_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    relevance_records: list[ArchetypeRelevanceRecord] = []

    for variant in DEFAULT_DIAGNOSTIC_VARIANTS:
        for buyer in buyers:
            metrics, events, relevance = _run_buyer_diagnostic_variant(
                variant=variant,
                buyer=buyer,
                houses=houses,
                competitor_offers=competitor_offers,
                valuation_estimates=valuation_estimates[buyer.buyer_id],
                bid_optimized_skill=bid_optimized_skill_by_buyer[buyer.buyer_id],
                simulation_config=simulation_config,
                diagnostic_config=config,
                offer_logger=offer_logger if variant == "full_system" else None,
            )
            metrics_rows.append(metrics)
            event_rows.extend(events)
            relevance_records.extend(relevance)

    offer_log = offer_logger.to_frame()
    metrics_frame = pd.DataFrame(metrics_rows)
    events_frame = pd.DataFrame(event_rows)
    relevance_frame = pd.DataFrame([asdict(record) for record in relevance_records])

    diagnostic_tables = compute_diagnostic_tables(
        offer_log=offer_log,
        relevance_frame=relevance_frame,
        bootstrap_iterations=config.bootstrap_iterations,
        seed=config.seed,
    )
    decomposition = compute_decomposition_table(
        metrics_frame,
        bootstrap_iterations=config.bootstrap_iterations,
        seed=config.seed,
    )

    offer_log_csv = output_dir / "full_system_offer_log.csv"
    event_log_csv = output_dir / "diagnostic_offer_events.csv"
    buyer_metrics_csv = output_dir / "diagnostic_buyer_metrics.csv"
    decomposition_csv = output_dir / "decomposition_table.csv"
    relevance_csv = output_dir / "archetype_relevance.csv"
    offer_log.to_csv(offer_log_csv, index=False)
    events_frame.to_csv(event_log_csv, index=False)
    metrics_frame.to_csv(buyer_metrics_csv, index=False)
    decomposition.to_csv(decomposition_csv, index=False)
    relevance_frame.to_csv(relevance_csv, index=False)

    plots = write_diagnostic_plots(
        output_dir=plots_dir,
        offer_log=offer_log,
        events_frame=events_frame,
        relevance_frame=relevance_frame,
    )

    diagnostics_results_md = output_dir / "diagnostics_results.md"
    diagnosis_md = output_dir / "diagnosis.md"
    write_diagnostics_results_md(
        diagnostics_results_md,
        config=config,
        diagnostic_tables=diagnostic_tables,
        decomposition=decomposition,
        paths={
            "offer_log": offer_log_csv,
            "event_log": event_log_csv,
            "buyer_metrics": buyer_metrics_csv,
            "archetype_relevance": relevance_csv,
        },
    )
    write_diagnosis_md(
        diagnosis_md,
        diagnostic_tables=diagnostic_tables,
        decomposition=decomposition,
    )

    return DiagnosticArtifacts(
        output_dir=output_dir,
        offer_log_csv=offer_log_csv,
        event_log_csv=event_log_csv,
        buyer_metrics_csv=buyer_metrics_csv,
        diagnostics_results_md=diagnostics_results_md,
        diagnosis_md=diagnosis_md,
        decomposition_csv=decomposition_csv,
        plots=plots,
        diagnostics_results=diagnostic_tables,
        decomposition=decomposition,
    )


def _run_buyer_diagnostic_variant(
    *,
    variant: str,
    buyer: Buyer,
    houses: list[House],
    competitor_offers: Mapping[int, list[Offer]],
    valuation_estimates: Mapping[int, float],
    bid_optimized_skill: float,
    simulation_config: SimulationConfig,
    diagnostic_config: DiagnosticsRunConfig,
    offer_logger: FullSystemOfferLogger | None,
) -> tuple[dict[str, object], list[dict[str, object]], list[ArchetypeRelevanceRecord]]:
    auction = FirstPriceSealedBidAuction(tau=simulation_config.auction_tau)
    emotional_capital = buyer.emotional_capital
    cumulative_surplus = 0.0
    offers_made = 0
    wins = 0
    first_win_day: float | None = None
    overpayments: list[float] = []
    events: list[dict[str, object]] = []
    relevance_records: list[ArchetypeRelevanceRecord] = []

    for houses_seen, house in enumerate(houses):
        if house.arrival_day > simulation_config.days:
            continue
        if simulation_config.stop_on_first_win and wins > 0:
            break
        if emotional_capital <= 0:
            break

        decision = _diagnostic_variant_decision(
            variant=variant,
            buyer=buyer,
            house=house,
            houses_seen=houses_seen,
            valuation_estimate=valuation_estimates[house.house_id],
            bid_optimized_skill=bid_optimized_skill,
            simulation_config=simulation_config,
            diagnostic_config=diagnostic_config,
        )

        if not decision.should_offer or decision.offer is None:
            continue

        offers_made += 1
        true_private_value = buyer.latent_valuation(house)
        buyer_offer = replace(decision.offer, buyer_id=f"{BUYER_OFFER_PREFIX}{buyer.buyer_id}")
        auction_rng = _diagnostic_rng(
            diagnostic_config.seed,
            "auction",
            buyer.buyer_id,
            house.house_id,
        )
        cost_rng = _diagnostic_rng(
            diagnostic_config.seed,
            "contingency_cost",
            buyer.buyer_id,
            house.house_id,
        )

        if variant == "full_system" and decision.oracle_counterfactual is not None:
            oracle_costs = sample_contingency_costs(
                decision.oracle_counterfactual.offer,
                house,
                clone_rng_at_current_state(cost_rng),
            )
            auction_pair = run_paired_real_and_oracle_auctions(
                auction=auction,
                house=house,
                real_offer=buyer_offer,
                oracle_offer=decision.oracle_counterfactual.offer,
                competitor_offers=competitor_offers.get(house.house_id, []),
                auction_rng=auction_rng,
                v_true=true_private_value,
                oracle_contingency_costs=oracle_costs,
            )
            result = auction_pair.real_result
            oracle_outcome = auction_pair.oracle_outcome
        else:
            result = auction.run(
                house.seller,
                [buyer_offer, *competitor_offers.get(house.house_id, [])],
                auction_rng,
            )
            oracle_outcome = None

        did_win = result.winner is not None and result.winner.buyer_id == buyer_offer.buyer_id
        contingency_costs = (
            sample_contingency_costs(buyer_offer, house, clone_rng_at_current_state(cost_rng))
            if did_win
            else None
        )
        total_contingency_cost = None if contingency_costs is None else contingency_costs.total
        realized_surplus = (
            true_private_value - (buyer_offer.price + total_contingency_cost)
            if did_win and total_contingency_cost is not None
            else 0.0
        )

        if did_win:
            wins += 1
            cumulative_surplus += realized_surplus
            overpayments.append(buyer_offer.price - true_private_value)
            if first_win_day is None:
                first_win_day = house.arrival_day
        else:
            emotional_capital = max(
                0.0,
                emotional_capital - simulation_config.loss_emotional_cost,
            )

        if offer_logger is not None:
            if decision.posterior is None or decision.oracle_counterfactual is None:
                raise ValueError("full_system diagnostic decision missing posterior/oracle data")
            offer_logger.append_from_decision(
                simulation_seed=diagnostic_config.seed,
                context=_full_system_context(
                    buyer=buyer,
                    house=house,
                    houses_seen=houses_seen,
                    valuation_estimate=valuation_estimates[house.house_id],
                    signal=_full_system_signal(
                        house,
                        buyer.buyer_id,
                        diagnostic_config.seed,
                        simulation_config,
                    ),
                    simulation_config=simulation_config,
                ),
                house=house,
                posterior=decision.posterior,
                decision=StrategyDecision(
                    strategy=StrategyName.FULL_SYSTEM,
                    should_offer=True,
                    offer=decision.offer,
                    estimated_win_probability=decision.estimated_win_probability,
                    expected_surplus=decision.expected_surplus,
                    reason=decision.reason,
                ),
                v_true=true_private_value,
                oracle_counterfactual=decision.oracle_counterfactual,
                oracle_outcome=oracle_outcome
                if oracle_outcome is not None
                else OracleAuctionOutcome(False, None, None, None),
                won=did_win,
                price_paid=buyer_offer.price if did_win else None,
                contingency_costs=contingency_costs,
            )
            relevance_records.append(
                compute_archetype_relevance_record(
                    buyer=buyer,
                    house=house,
                    houses_seen=houses_seen,
                    valuation_estimate=valuation_estimates[house.house_id],
                    realized_surplus=realized_surplus if did_win else 0.0,
                    simulation_config=simulation_config,
                    diagnostic_config=diagnostic_config,
                )
            )

        events.append(
            {
                "buyer_id": buyer.buyer_id,
                "strategy": variant,
                "house_id": house.house_id,
                "arrival_day": house.arrival_day,
                "offer_price": buyer_offer.price,
                "true_private_value": true_private_value,
                "estimated_private_value": valuation_estimates[house.house_id],
                "bid_minus_v_true": buyer_offer.price - true_private_value,
                "did_win": did_win,
                "pre_contingency_surplus": true_private_value - buyer_offer.price
                if did_win
                else 0.0,
                "contingency_cost": total_contingency_cost if did_win else 0.0,
                "realized_surplus": realized_surplus if did_win else 0.0,
                "contingency_strength": buyer_offer.contingency_strength,
                "close_probability": buyer_offer.close_probability,
                "winning_price": result.winning_price,
            }
        )

    metrics = {
        "buyer_id": buyer.buyer_id,
        "strategy": variant,
        "cumulative_surplus": float(cumulative_surplus),
        "did_win": wins > 0,
        "time_to_first_win": float(
            first_win_day if first_win_day is not None else simulation_config.days
        ),
        "offers_made": offers_made,
        "wins": wins,
        "win_rate_per_offer": float(wins / offers_made) if offers_made else 0.0,
        "mean_overpayment_when_winning": float(np.mean(overpayments)) if overpayments else 0.0,
        "emotional_capital_remaining": float(emotional_capital),
    }
    return metrics, events, relevance_records


def _diagnostic_variant_decision(
    *,
    variant: str,
    buyer: Buyer,
    house: House,
    houses_seen: int,
    valuation_estimate: float,
    bid_optimized_skill: float,
    simulation_config: SimulationConfig,
    diagnostic_config: DiagnosticsRunConfig,
) -> VariantDecision:
    if variant in {"naive", "experienced", "bid_optimized"}:
        strategy = _baseline_strategy(variant, diagnostic_config.strategy_config)
        signal = _baseline_signal(
            house=house,
            buyer_id=buyer.buyer_id,
            strategy=variant,
            skill=bid_optimized_skill,
            seed=diagnostic_config.seed,
            simulation_config=simulation_config,
        )
        context = _context(
            buyer=buyer,
            house=house,
            houses_seen=houses_seen,
            valuation_estimate=valuation_estimate,
            signal=signal,
            simulation_config=simulation_config,
        )
        decision = strategy.decide(
            context,
            _diagnostic_rng(diagnostic_config.seed, "decision", variant, buyer.buyer_id, house.house_id),
        )
        return VariantDecision(
            should_offer=decision.should_offer,
            offer=decision.offer,
            estimated_win_probability=decision.estimated_win_probability,
            expected_surplus=decision.expected_surplus,
            reason=decision.reason,
        )

    full_strategy = FullSystemStrategy(diagnostic_config.strategy_config)
    full_signal = _full_system_signal(
        house,
        buyer.buyer_id,
        diagnostic_config.seed,
        simulation_config,
    )
    context = _full_system_context(
        buyer=buyer,
        house=house,
        houses_seen=houses_seen,
        valuation_estimate=valuation_estimate,
        signal=full_signal,
        simulation_config=simulation_config,
    )

    if variant == "full_search_bid_optimized":
        should_offer = ExperiencedStrategy(diagnostic_config.strategy_config).should_consider(context)
    else:
        should_offer = full_strategy.should_consider(context)

    if not should_offer:
        return VariantDecision(
            should_offer=False,
            offer=None,
            estimated_win_probability=0.0,
            expected_surplus=0.0,
            reason="filtered_by_search",
        )

    paired = compute_real_and_oracle_offer_pair(
        source_strategy=full_strategy,
        context=context,
        house=house,
        rng=_diagnostic_rng(diagnostic_config.seed, "decision", variant, buyer.buyer_id, house.house_id),
    )
    full_decision = paired.real_decision

    if variant in {"full_system", "full_search_bid_optimized"}:
        return VariantDecision(
            should_offer=True,
            offer=full_decision.offer,
            estimated_win_probability=full_decision.estimated_win_probability,
            expected_surplus=full_decision.expected_surplus,
            reason=full_decision.reason,
            posterior=paired.real_posterior,
            oracle_counterfactual=paired.oracle_counterfactual,
        )

    if variant == "full_oracle_offer":
        oracle_offer = paired.oracle_counterfactual.offer
        return VariantDecision(
            should_offer=True,
            offer=oracle_offer,
            estimated_win_probability=paired.oracle_counterfactual.expected_surplus_oracle
            / max(valuation_estimate - oracle_offer.price, 1e-9),
            expected_surplus=paired.oracle_counterfactual.expected_surplus_oracle,
            reason="oracle_offer_counterfactual",
            posterior=paired.real_posterior,
            oracle_counterfactual=paired.oracle_counterfactual,
        )

    bid_optimized_offer = BidOptimizedStrategy(diagnostic_config.strategy_config).make_offer(
        context,
        _diagnostic_rng(
            diagnostic_config.seed,
            "decision",
            "bid_optimized_swap",
            buyer.buyer_id,
            house.house_id,
        ),
    )
    if full_decision.offer is None:
        raise RuntimeError("full-system paired decision unexpectedly missing offer")

    if variant == "full_bid_level_bid_optimized":
        offer = replace(full_decision.offer, price=bid_optimized_offer.price)
        reason = "bid_level_swapped_to_bid_optimized"
    elif variant == "full_contingency_bid_optimized":
        offer = replace(
            full_decision.offer,
            close_probability=bid_optimized_offer.close_probability,
            contingency_strength=bid_optimized_offer.contingency_strength,
        )
        reason = "contingency_choices_swapped_to_bid_optimized"
    else:
        raise ValueError(f"unknown diagnostic variant: {variant}")

    win_probability = _full_system_win_probability(
        context=context,
        offer=offer,
        posterior=paired.real_posterior,
        config=diagnostic_config.strategy_config,
    )
    expected_surplus = (valuation_estimate - offer.price) * win_probability
    return VariantDecision(
        should_offer=True,
        offer=offer,
        estimated_win_probability=float(win_probability),
        expected_surplus=float(expected_surplus),
        reason=reason,
        posterior=paired.real_posterior,
        oracle_counterfactual=paired.oracle_counterfactual,
    )


def _baseline_strategy(
    variant: str,
    strategy_config: StrategyConfig,
) -> BuyerAgentStrategy:
    if variant == "naive":
        return NaiveStrategy(strategy_config)
    if variant == "experienced":
        return ExperiencedStrategy(strategy_config)
    if variant == "bid_optimized":
        return BidOptimizedStrategy(strategy_config)
    raise ValueError(f"unsupported baseline variant: {variant}")


def _context(
    *,
    buyer: Buyer,
    house: House,
    houses_seen: int,
    valuation_estimate: float,
    signal: ListingAgentSignal,
    simulation_config: SimulationConfig,
) -> DecisionContext:
    return DecisionContext(
        buyer=buyer,
        listing=ListingView.from_house(house),
        signal=signal,
        estimated_private_value=valuation_estimate,
        houses_seen=houses_seen,
        search_config=simulation_config.search_config,
    )


def _full_system_context(
    *,
    buyer: Buyer,
    house: House,
    houses_seen: int,
    valuation_estimate: float,
    signal: ListingAgentSignal,
    simulation_config: SimulationConfig,
) -> DecisionContext:
    return _context(
        buyer=buyer,
        house=house,
        houses_seen=houses_seen,
        valuation_estimate=valuation_estimate,
        signal=signal,
        simulation_config=simulation_config,
    )


def _full_system_signal(
    house: House,
    buyer_id: int,
    seed: int,
    simulation_config: SimulationConfig,
) -> ListingAgentSignal:
    return observe_listing_signal(
        house,
        skill=0.85,
        rng=_diagnostic_rng(seed, "signal", "full_system", buyer_id, house.house_id),
        config=simulation_config.signal_config,
    )


def _baseline_signal(
    *,
    house: House,
    buyer_id: int,
    strategy: str,
    skill: float,
    seed: int,
    simulation_config: SimulationConfig,
) -> ListingAgentSignal:
    if strategy == "naive":
        skill = 0.25
    elif strategy == "experienced":
        skill = 0.60
    return observe_listing_signal(
        house,
        skill=skill,
        rng=_diagnostic_rng(seed, "signal", strategy, buyer_id, house.house_id),
        config=simulation_config.signal_config,
    )


def _skill_by_buyer_for_strategy(
    buyers: list[Buyer],
    strategy: BuyerAgentStrategy,
    seed: int,
    *,
    strategy_index: int,
) -> dict[int, float]:
    rng = np.random.default_rng(seed + 10_000 + strategy_index)
    return {buyer.buyer_id: strategy.sample_skill(rng) for buyer in buyers}


def _diagnostic_rng(seed: int, *parts: object) -> np.random.Generator:
    text = "|".join([str(seed), *[str(part) for part in parts]])
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little", signed=False)
    return np.random.default_rng(value)


def sample_contingency_costs(
    offer: Offer,
    house: House,
    rng: np.random.Generator,
) -> ContingencyCostRealization:
    """Sample post-close costs from current scalar waiver representation."""

    contingency_vector = derive_contingency_vector(offer)
    repair_event_draw = rng.random()
    repair_ratio_draw = rng.lognormal(mean=np.log(0.012), sigma=0.65)
    appraisal_noise_draw = rng.normal(0.0, 0.025)
    financing_event_draw = rng.random()
    financing_ratio_draw = rng.lognormal(mean=np.log(0.008), sigma=0.50)

    repair_cost = 0.0
    if contingency_vector.inspection_waived and repair_event_draw < 0.35:
        repair_cost = min(0.060 * offer.price, repair_ratio_draw * house.list_price)

    appraisal_gap_cost = 0.0
    if contingency_vector.appraisal_gap_waived:
        appraised_value = house.market_value * (1.0 + appraisal_noise_draw)
        appraisal_gap_cost = max(0.0, offer.price - appraised_value)

    financing_fallthrough_cost = 0.0
    if contingency_vector.financing_waived and financing_event_draw > offer.close_probability:
        financing_fallthrough_cost = financing_ratio_draw * offer.price

    return ContingencyCostRealization(
        repair_cost=float(repair_cost),
        appraisal_gap_cost=float(appraisal_gap_cost),
        financing_fallthrough_cost=float(financing_fallthrough_cost),
    )


def compute_archetype_relevance_record(
    *,
    buyer: Buyer,
    house: House,
    houses_seen: int,
    valuation_estimate: float,
    realized_surplus: float,
    simulation_config: SimulationConfig,
    diagnostic_config: DiagnosticsRunConfig,
) -> ArchetypeRelevanceRecord:
    true_private_value = buyer.latent_valuation(house)
    offers: list[Offer] = []
    for archetype in SellerArchetype:
        posterior = {
            candidate: 1.0 if candidate == archetype else 0.0
            for candidate in SellerArchetype
        }
        signal = ListingAgentSignal(
            house_id=house.house_id,
            observed_at_day=house.arrival_day,
            observed_archetype=archetype,
            estimated_n_competitors=house.n_competitors,
            estimated_price_floor=house.seller.price_floor,
            skill=1.0,
        )
        context = _context(
            buyer=buyer,
            house=house,
            houses_seen=houses_seen,
            valuation_estimate=true_private_value,
            signal=signal,
            simulation_config=simulation_config,
        )
        strategy = _OracleInferenceFullSystemStrategy(
            posterior,
            FullSystemStrategy(diagnostic_config.strategy_config),
        )
        offers.append(
            strategy.make_offer(
                context,
                _diagnostic_rng(
                    diagnostic_config.seed,
                    "archetype_relevance",
                    buyer.buyer_id,
                    house.house_id,
                    archetype.value,
                ),
            )
        )

    bid_diffs = [
        abs(first.price - second.price)
        for index, first in enumerate(offers)
        for second in offers[index + 1 :]
    ]
    contingency_vectors = [derive_contingency_vector(offer) for offer in offers]
    contingency_diffs = [
        _contingency_vector_distance(first, second)
        for index, first in enumerate(contingency_vectors)
        for second in contingency_vectors[index + 1 :]
    ]
    bid_pairwise_abs_diff = float(np.mean(bid_diffs))
    contingency_pairwise_abs_diff = float(np.mean(contingency_diffs))
    bid_pairwise_abs_diff_pct_list = bid_pairwise_abs_diff / house.list_price
    archetype_variance_score = float(
        np.std([offer.price / house.list_price for offer in offers])
        + contingency_pairwise_abs_diff
    )
    return ArchetypeRelevanceRecord(
        buyer_id=buyer.buyer_id,
        house_id=house.house_id,
        realized_surplus=float(realized_surplus),
        bid_pairwise_abs_diff=bid_pairwise_abs_diff,
        bid_pairwise_abs_diff_pct_list=float(bid_pairwise_abs_diff_pct_list),
        contingency_pairwise_abs_diff=contingency_pairwise_abs_diff,
        archetype_variance_score=archetype_variance_score,
    )


def _contingency_vector_distance(
    first: ContingencyVector,
    second: ContingencyVector,
) -> float:
    values = [
        first.inspection_waived != second.inspection_waived,
        first.appraisal_gap_waived != second.appraisal_gap_waived,
        first.financing_waived != second.financing_waived,
    ]
    return float(np.mean(values))


def compute_diagnostic_tables(
    *,
    offer_log: pd.DataFrame,
    relevance_frame: pd.DataFrame,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, pd.DataFrame]:
    wins = offer_log[offer_log["won"]].copy()
    if wins.empty:
        raise ValueError("FULL_SYSTEM produced no wins; diagnostics require winning offers")

    wins["curse_gap"] = wins["v_hat"] - wins["v_true"]
    wins["bid_above_truth"] = wins["bid_price"] - wins["v_true"]
    wins["bid_above_estimate"] = wins["bid_price"] - wins["v_hat"]
    wins["pre_contingency_surplus"] = wins["v_true"] - wins["bid_price"]
    wins["contingency_cost"] = wins["total_contingency_cost"].fillna(0.0)

    diagnostic_a = _ci_table(
        wins,
        ["curse_gap", "bid_above_truth", "bid_above_estimate"],
        bootstrap_iterations=bootstrap_iterations,
        seed=seed + 1_000,
    )
    diagnostic_b = _ci_table(
        wins,
        ["pre_contingency_surplus", "contingency_cost", "realized_surplus"],
        bootstrap_iterations=bootstrap_iterations,
        seed=seed + 2_000,
    )
    waiver_rows = []
    waiver_specs = [
        ("inspection_waived", "repair_cost"),
        ("appraisal_gap_waived", "appraisal_gap_cost"),
        ("financing_waived", "financing_fallthrough_cost"),
    ]
    for waiver_column, cost_column in waiver_specs:
        waived = wins[wins[waiver_column]]
        waiver_rows.append(
            {
                "waiver": waiver_column,
                "fraction_of_wins_waived": float(wins[waiver_column].mean()),
                "mean_cost_conditional_on_waiver": float(waived[cost_column].mean())
                if not waived.empty
                else 0.0,
                "n_waived_wins": int(waived.shape[0]),
            }
        )
    waiver_summary = pd.DataFrame(waiver_rows)

    diagnostic_c = compute_archetype_relevance_summary(
        relevance_frame,
        bootstrap_iterations=bootstrap_iterations,
        seed=seed + 3_000,
    )
    return {
        "diagnostic_a": diagnostic_a,
        "diagnostic_b": diagnostic_b,
        "waiver_summary": waiver_summary,
        "diagnostic_c": diagnostic_c,
    }


def _ci_table(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    bootstrap_iterations: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for index, column in enumerate(columns):
        mean, ci_low, ci_high = bootstrap_mean_ci(
            frame[column].astype(float),
            iterations=bootstrap_iterations,
            seed=seed + index,
        )
        rows.append(
            {
                "metric": column,
                "mean": mean,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n": int(frame[column].notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def compute_archetype_relevance_summary(
    relevance_frame: pd.DataFrame,
    *,
    bootstrap_iterations: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for column in [
        "bid_pairwise_abs_diff",
        "bid_pairwise_abs_diff_pct_list",
        "contingency_pairwise_abs_diff",
    ]:
        mean, ci_low, ci_high = bootstrap_mean_ci(
            relevance_frame[column].astype(float),
            iterations=bootstrap_iterations,
            seed=seed + len(rows),
        )
        rows.append(
            {
                "metric": column,
                "mean": mean,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n": int(relevance_frame.shape[0]),
            }
        )

    house_level = (
        relevance_frame.groupby("house_id", as_index=False)
        .agg(
            archetype_variance_score=("archetype_variance_score", "mean"),
            bid_pairwise_abs_diff_pct_list=("bid_pairwise_abs_diff_pct_list", "mean"),
            realized_surplus=("realized_surplus", "mean"),
        )
        .dropna()
    )
    correlation = (
        float(
            house_level["archetype_variance_score"].corr(
                house_level["realized_surplus"],
            )
        )
        if house_level.shape[0] > 1
        else np.nan
    )
    rows.append(
        {
            "metric": "corr_archetype_variance_with_realized_surplus",
            "mean": correlation,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "n": int(house_level.shape[0]),
        }
    )
    return pd.DataFrame(rows)


def compute_decomposition_table(
    metrics_frame: pd.DataFrame,
    *,
    bootstrap_iterations: int,
    seed: int,
) -> pd.DataFrame:
    pivot = metrics_frame.pivot(index="buyer_id", columns="strategy", values="cumulative_surplus")
    paired = pivot.dropna(subset=["full_system", "bid_optimized"])
    total_deficit_values = paired["bid_optimized"] - paired["full_system"]
    total_deficit_mean, total_deficit_low, total_deficit_high = bootstrap_mean_ci(
        total_deficit_values,
        iterations=bootstrap_iterations,
        seed=seed + 4_000,
    )
    rows = [
        {
            "channel": "Total deficit: bid_optimized - FULL_SYSTEM",
            "counterfactual_strategy": "bid_optimized",
            "mean_full_system_counterfactual_surplus": float(paired["bid_optimized"].mean()),
            "mean_gap_closed_by_swap": total_deficit_mean,
            "ci_low": total_deficit_low,
            "ci_high": total_deficit_high,
            "share_of_total_deficit": 1.0,
            "n": int(paired.shape[0]),
        }
    ]

    contribution_sum = 0.0
    for offset, (variant, channel) in enumerate(DECOMPOSITION_CHANNELS.items(), start=1):
        channel_paired = pivot.dropna(subset=["full_system", variant])
        contributions = channel_paired[variant] - channel_paired["full_system"]
        mean, ci_low, ci_high = bootstrap_mean_ci(
            contributions,
            iterations=bootstrap_iterations,
            seed=seed + 4_000 + offset,
        )
        contribution_sum += mean
        rows.append(
            {
                "channel": channel,
                "counterfactual_strategy": variant,
                "mean_full_system_counterfactual_surplus": float(channel_paired[variant].mean()),
                "mean_gap_closed_by_swap": mean,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "share_of_total_deficit": mean / total_deficit_mean
                if total_deficit_mean != 0
                else np.nan,
                "n": int(channel_paired.shape[0]),
            }
        )

    residual = total_deficit_mean - contribution_sum
    rows.append(
        {
            "channel": "Residual / interactions",
            "counterfactual_strategy": "not_directly_swapped",
            "mean_full_system_counterfactual_surplus": np.nan,
            "mean_gap_closed_by_swap": residual,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "share_of_total_deficit": residual / total_deficit_mean
            if total_deficit_mean != 0
            else np.nan,
            "n": int(paired.shape[0]),
        }
    )
    return pd.DataFrame(rows)


def write_diagnostic_plots(
    *,
    output_dir: Path,
    offer_log: pd.DataFrame,
    events_frame: pd.DataFrame,
    relevance_frame: pd.DataFrame,
) -> dict[str, Path]:
    plots = {
        "v_hat_vs_v_true": output_dir / "v_hat_vs_v_true_full_system_wins.png",
        "bid_minus_truth": output_dir / "bid_minus_v_true_by_strategy.png",
        "surplus_decomposition": output_dir / "realized_surplus_decomposed_by_contingency.png",
        "archetype_variance": output_dir / "per_house_cross_archetype_variance.png",
    }
    _plot_v_hat_vs_v_true(offer_log, plots["v_hat_vs_v_true"])
    _plot_bid_minus_truth(events_frame, plots["bid_minus_truth"])
    _plot_surplus_decomposition(offer_log, plots["surplus_decomposition"])
    _plot_archetype_variance(relevance_frame, plots["archetype_variance"])
    return plots


def _plot_v_hat_vs_v_true(offer_log: pd.DataFrame, output_path: Path) -> None:
    wins = offer_log[offer_log["won"]]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(wins["v_true"], wins["v_hat"], alpha=0.72, edgecolor="none")
    lower = float(min(wins["v_true"].min(), wins["v_hat"].min()))
    upper = float(max(wins["v_true"].max(), wins["v_hat"].max()))
    ax.plot([lower, upper], [lower, upper], color="black", linestyle="--", linewidth=1)
    ax.set_title("FULL_SYSTEM Wins: Estimated vs True Buyer Value")
    ax.set_xlabel("V_true")
    ax.set_ylabel("V_hat")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_bid_minus_truth(events_frame: pd.DataFrame, output_path: Path) -> None:
    strategies = ["naive", "experienced", "bid_optimized", "full_system"]
    values = [
        events_frame.loc[events_frame["strategy"] == strategy, "bid_minus_v_true"].to_numpy()
        for strategy in strategies
    ]
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    ax.boxplot(values, labels=strategies, showfliers=False)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Submitted Bid Minus True Buyer Value")
    ax.set_ylabel("bid - V_true")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_surplus_decomposition(offer_log: pd.DataFrame, output_path: Path) -> None:
    wins = offer_log[offer_log["won"]].copy()
    wins["pre_contingency_surplus"] = wins["v_true"] - wins["bid_price"]
    means = {
        "pre_contingency_surplus": wins["pre_contingency_surplus"].mean(),
        "contingency_cost": -wins["total_contingency_cost"].fillna(0.0).mean(),
        "realized_surplus": wins["realized_surplus"].mean(),
    }
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    colors = ["#4C78A8", "#E45756", "#72B7B2"]
    ax.bar(means.keys(), means.values(), color=colors)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("FULL_SYSTEM Win Surplus Decomposition")
    ax.set_ylabel("Mean dollars per win")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_archetype_variance(relevance_frame: pd.DataFrame, output_path: Path) -> None:
    house_level = (
        relevance_frame.groupby("house_id", as_index=False)
        .agg(
            archetype_variance_score=("archetype_variance_score", "mean"),
            bid_pairwise_abs_diff_pct_list=("bid_pairwise_abs_diff_pct_list", "mean"),
            realized_surplus=("realized_surplus", "mean"),
        )
        .dropna()
    )
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    scatter = ax.scatter(
        house_level["bid_pairwise_abs_diff_pct_list"] * 100.0,
        house_level["realized_surplus"],
        c=house_level["archetype_variance_score"],
        cmap="viridis",
        alpha=0.75,
        edgecolor="none",
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Archetype-Specific Optimal Offer Variation")
    ax.set_xlabel("Mean pairwise optimal bid difference (% of list)")
    ax.set_ylabel("Mean FULL_SYSTEM realized surplus on house")
    ax.grid(alpha=0.25)
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Archetype variance score")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_diagnostics_results_md(
    path: Path,
    *,
    config: DiagnosticsRunConfig,
    diagnostic_tables: dict[str, pd.DataFrame],
    decomposition: pd.DataFrame,
    paths: Mapping[str, Path],
) -> None:
    sections = [
        "# Diagnostics Results",
        "",
        f"Run parameters: seed={config.seed}, buyers={config.n_buyers}, houses={config.n_houses}, bootstrap_iterations={config.bootstrap_iterations}.",
        "",
        "## Diagnostic A - Winner's Curse Test",
        "",
        _markdown_table(diagnostic_tables["diagnostic_a"]),
        "",
        "## Diagnostic B - Contingency Mispricing Test",
        "",
        _markdown_table(diagnostic_tables["diagnostic_b"]),
        "",
        "### Waiver Frequencies And Conditional Costs",
        "",
        _markdown_table(diagnostic_tables["waiver_summary"]),
        "",
        "## Diagnostic C - Archetype Relevance Test",
        "",
        _markdown_table(diagnostic_tables["diagnostic_c"]),
        "",
        "## Decomposition: FULL_SYSTEM Deficit Versus bid_optimized",
        "",
        "Positive `mean_gap_closed_by_swap` means the swap improves FULL_SYSTEM surplus and closes the deficit versus bid_optimized.",
        "",
        _markdown_table(decomposition),
        "",
        "## Structured Outputs",
        "",
    ]
    sections.extend(f"- {name}: `{value}`" for name, value in paths.items())
    path.write_text("\n".join(sections) + "\n", encoding="utf-8")


def write_diagnosis_md(
    path: Path,
    *,
    diagnostic_tables: dict[str, pd.DataFrame],
    decomposition: pd.DataFrame,
) -> None:
    diagnostic_a = diagnostic_tables["diagnostic_a"].set_index("metric")
    diagnostic_b = diagnostic_tables["diagnostic_b"].set_index("metric")
    diagnostic_c = diagnostic_tables["diagnostic_c"].set_index("metric")

    curse_gap = diagnostic_a.loc["curse_gap"]
    pre_surplus = diagnostic_b.loc["pre_contingency_surplus"]
    contingency_cost = diagnostic_b.loc["contingency_cost"]
    realized_surplus = diagnostic_b.loc["realized_surplus"]
    archetype_bid_diff_pct = diagnostic_c.loc["bid_pairwise_abs_diff_pct_list"]

    winner_curse_fires = curse_gap["ci_low"] > 0
    pre_contingency_negative = pre_surplus["ci_high"] < 0
    contingency_implicated = contingency_cost["ci_low"] > 0
    contingency_primary = (
        curse_gap["ci_low"] <= 0 <= curse_gap["ci_high"]
        and pre_surplus["ci_low"] > 0
        and realized_surplus["ci_high"] < 0
    )
    archetype_overhead = archetype_bid_diff_pct["mean"] < 0.01

    if winner_curse_fires and pre_contingency_negative and contingency_implicated:
        primary = "Both winner's curse and contingency costs are present; by the pre-registered rule, winner's curse is the larger primary issue because surplus is already negative before contingency costs."
    elif winner_curse_fires and pre_contingency_negative:
        primary = "Primary cause = winner's curse."
    elif contingency_primary:
        primary = "Primary cause = contingency mispricing."
    else:
        primary = "Unknown or mixed failure mode under the pre-registered rules."

    residual_row = decomposition[decomposition["channel"] == "Residual / interactions"].iloc[0]
    residual_abs_share = abs(float(residual_row["share_of_total_deficit"]))
    residual_note = "Residual is within the 20% threshold."
    if residual_abs_share > 0.20:
        residual_note = (
            "Residual exceeds 20% of the total deficit. Plausible remaining channels include "
            "signal-skill differences between FULL_SYSTEM and bid_optimized, nonlinear search/bid/term "
            "interactions, stop-on-first-win path dependence, seller softmax interactions with competitor "
            "offers, and valuation-estimate selection effects not captured by one-channel swaps."
        )

    lines = [
        "# Diagnosis",
        "",
        "This applies the pre-registered interpretation rules in `diagnostics_interpretation.md`.",
        "",
        f"## Primary Finding\n\n{primary}",
        "",
        "## Rule Checks",
        "",
        f"- Winner's curse: curse_gap mean={curse_gap['mean']:.2f}, 95% CI [{curse_gap['ci_low']:.2f}, {curse_gap['ci_high']:.2f}].",
        f"- Pre-contingency surplus: mean={pre_surplus['mean']:.2f}, 95% CI [{pre_surplus['ci_low']:.2f}, {pre_surplus['ci_high']:.2f}].",
        f"- Contingency cost: mean={contingency_cost['mean']:.2f}, 95% CI [{contingency_cost['ci_low']:.2f}, {contingency_cost['ci_high']:.2f}].",
        f"- Realized surplus: mean={realized_surplus['mean']:.2f}, 95% CI [{realized_surplus['ci_low']:.2f}, {realized_surplus['ci_high']:.2f}].",
        f"- Archetype bid difference: mean={100.0 * archetype_bid_diff_pct['mean']:.3f}% of list price.",
        "",
        "## Archetype Relevance",
        "",
        (
            "The <1% rule fires: archetype inference is overhead under this diagnostic run."
            if archetype_overhead
            else "The <1% rule does not fire: optimal offers vary by archetype enough that inference could matter."
        ),
        "",
        "## Decomposition Residual",
        "",
        residual_note,
        "",
        "## Contingency Caveat",
        "",
        "Because waivers are derived from a scalar `contingency_strength`, Diagnostic B can only show that contingencies are implicated in surplus destruction. It cannot distinguish whether separate waiver levers would solve this from whether the optimizer would still mis-price those levers.",
        "",
        "No code fixes are proposed in this phase.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.4f}"
            )
    headers = list(formatted.columns)
    rows = formatted.astype(str).values.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)
