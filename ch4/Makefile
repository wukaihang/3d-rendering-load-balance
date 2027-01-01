SHELL := /bin/bash
.SHELLFLAGS := --norc -eu -o pipefail -c
.DEFAULT_GOAL := help

HERE := $(CURDIR)
CHECK_31 := python3 -B tests/model-library-31/verify.py
POLICIES_31 := --check-only --policies count_key,count_table,feasible
.PHONY: help check

help:
	@echo "make check  Verify Chapter 4 history, coverage and scheduling records (CPU)"

check:
	cd $(HERE) && python3 -B tests/verification/history_tiles.py
	cd $(HERE) && python3 -B src/verification/verify_ranges.py results/verification
	cd $(HERE) && python3 -B src/verification/verify_cover.py
	cd $(HERE) && python3 -B src/verification/joint_placement.py
	cd $(HERE) && python3 -B analysis/supplement/placement.py
	cd $(HERE) && python3 -B analysis/verification/joint_report.py
	cd $(HERE) && python3 -B analysis/verification/stream_history.py
	cd $(HERE) && python3 -B analysis/verification/pool_report.py
	cd $(HERE) && python3 -B analysis/verification/stream_report.py
	cd $(HERE) && python3 -B tests/verification/verify_candidates.py
	cd $(HERE) && python3 -B analysis/model-library-31/rolling_report.py
	cd $(HERE) && python3 -B tests/model-library-31/verify_rolling.py results/model-library-31/paired
	cd $(HERE) && python3 -B tests/model-library-31/verify_rolling.py results/model-library-31/ablation
	cd $(HERE) && python3 -B tests/supplement/check_design.py
	cd $(HERE) && python3 -B analysis/supplement/transfer.py
	cd $(HERE) && FEASIBLE_MARGIN=12 $(CHECK_31) results/model-library-31/placement31 $(POLICIES_31)
	cd $(HERE) && FEASIBLE_MARGIN=6 $(CHECK_31) results/model-library-31/placement31-6 $(POLICIES_31)
