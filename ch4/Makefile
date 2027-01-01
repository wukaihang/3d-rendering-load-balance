SHELL := /bin/bash
.SHELLFLAGS := --norc -eu -o pipefail -c
.DEFAULT_GOAL := help

HERE := $(CURDIR)
CHECK_31 := python3 -B code/model-library-31/verify.py
POLICIES_31 := --check-only --policies count_key,count_table,feasible
.PHONY: help check

help:
	@echo "make check  Verify Chapter 4 history, coverage and scheduling records (CPU)"

check:
	cd $(HERE) && python3 -B code/verification/history_tiles.py
	cd $(HERE) && python3 -B code/verification/verify_ranges.py code/verification/区间实测
	cd $(HERE) && python3 -B code/verification/verify_cover.py
	cd $(HERE) && python3 -B code/verification/joint_placement.py
	cd $(HERE) && python3 -B code/verification/joint_report.py
	cd $(HERE) && python3 -B code/verification/stream_history.py
	cd $(HERE) && python3 -B code/verification/pool_report.py
	cd $(HERE) && python3 -B code/verification/stream_report.py
	cd $(HERE) && python3 -B code/verification/verify_candidates.py
	cd $(HERE) && python3 -B code/model-library-31/rolling_report.py
	cd $(HERE) && python3 -B code/model-library-31/verify_rolling.py code/model-library-31/实测/paired
	cd $(HERE) && python3 -B code/model-library-31/verify_rolling.py code/model-library-31/实测/ablation
	cd $(HERE) && FEASIBLE_MARGIN=12 $(CHECK_31) code/model-library-31/实测/placement31 $(POLICIES_31)
	cd $(HERE) && FEASIBLE_MARGIN=6 $(CHECK_31) code/model-library-31/实测/placement31-6 $(POLICIES_31)
