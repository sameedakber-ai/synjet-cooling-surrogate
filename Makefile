# One command reproduces everything: `make all`.
# Parsed CFD results are committed under data/processed/, so a fresh clone
# regenerates every result and figure without OpenFOAM. Runs missing from the
# cache are computed with OpenFOAM 12 if it is installed.

UV     ?= uv
SJC    := $(UV) run --frozen sjc
CONFIG ?= configs/default.yaml
ARGS   := --config $(CONFIG)

.PHONY: all sync verify campaign surrogates interpret generalize pareto sensitivity report check-docs test lint format clean-runs

all: verify campaign surrogates interpret generalize pareto sensitivity report

sync:
	$(UV) sync --frozen

verify: sync        ## E0: channel Nusselt check, mesh and time step, conservation, corners
	$(SJC) verify $(ARGS)

campaign: sync      ## CFD design and holdout runs (cached)
	$(SJC) campaign $(ARGS)

surrogates: sync    ## E1: scalar GPs and the POD-GP field surrogate on the holdout
	$(SJC) surrogates $(ARGS)

interpret: sync     ## E2: flow POD and the power-law correlation
	$(SJC) interpret $(ARGS)

generalize: sync    ## E3: leave-one-condition-out extrapolation
	$(SJC) generalize $(ARGS)

pareto: sync        ## E4: Pareto front with posterior uncertainty, CFD check
	$(SJC) pareto $(ARGS)

sensitivity: sync   ## E5: Sobol indices on the GPs
	$(SJC) sensitivity $(ARGS)

report: sync        ## figures, results/summary.json, README and RESULTS_SUMMARY, consistency check
	$(SJC) report $(ARGS)
	$(SJC) check-docs $(ARGS)

check-docs: sync
	$(SJC) check-docs $(ARGS)

test: sync          ## unit and integration tests (analytic backend, no OpenFOAM)
	$(UV) run --frozen pytest

lint: sync
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

format: sync
	$(UV) run --frozen ruff format .

clean-runs:         ## delete raw OpenFOAM run directories (parsed results are kept)
	rm -rf runs/
