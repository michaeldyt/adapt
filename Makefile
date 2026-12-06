PYTHON ?= python3

.PHONY: help tables figure verify-inputs
help:
	@printf '%s\n' 'make tables  — replay the Stage 1 comparison and Stage 2/3 evaluation statistics' 'make figure  — plot adaptation curves and save their source tables (requires requirements/plot.txt)' 'Set PYTHON or OUT to change the interpreter or output directory.'

verify-inputs:
	sha256sum -c analysis/stage2_3/SHA256SUMS

tables: OUT ?= results/tables
tables: verify-inputs
	"$(PYTHON)" analysis/stage1/replay.py
	"$(PYTHON)" analysis/stage1/replay_four_factor.py
	"$(PYTHON)" analysis/stage2_3/regenerate.py --tables-only --output "$(OUT)"

figure: OUT ?= results/figure
figure: verify-inputs
	"$(PYTHON)" analysis/stage2_3/regenerate.py --output "$(OUT)"
