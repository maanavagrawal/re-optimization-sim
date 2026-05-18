# Re-Optimization Simulation

Discrete-event simulation for testing residential buyer-agent strategies.

The current model includes:

- Synthetic housing market generation
- Seller archetypes and stochastic first-price sealed-bid selection
- Noisy listing-agent signals with Bayesian posterior updates
- Buyer populations with private latent valuations and noisy value estimates
- Search and offer strategies: `naive`, `experienced`, `bid_optimized`, `full_system`
- FULL_SYSTEM ablations
- Paired auction-measured simulation runs
- Bootstrap CIs, pairwise comparisons, sensitivity sweeps, and plots

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Run Diagnostics

Seller behavior:

```bash
.venv/bin/python run_seller_visualization.py
```

Signal confusion:

```bash
.venv/bin/python run_signal_diagnostics.py
```

Strategy decision diagnostics:

```bash
.venv/bin/python run_strategy_diagnostics.py
```

Auction-measured simulation diagnostics:

```bash
.venv/bin/python run_simulation_diagnostics.py
```

Headline experiment with ablations and sensitivity sweeps:

```bash
.venv/bin/python run_experiment.py
```

For a faster local run:

```bash
.venv/bin/python run_experiment.py \
  --n-buyers 80 \
  --n-houses 220 \
  --sensitivity-buyers 35 \
  --sensitivity-houses 120 \
  --bootstrap-iterations 250
```

Outputs are written under `outputs/`.

