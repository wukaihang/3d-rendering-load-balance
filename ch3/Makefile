SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
HERE := $(CURDIR)
CH4 := $(abspath $(HERE)/../ch4)
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export PYTHONOPTIMIZE :=
export MPLBACKEND := Agg

.PHONY: help check tables reproduce verify-history publish check-release check-supplement supplement-pack

help:
	@echo "make check           Verify inputs, sources, tables and manuscript (CPU)"
	@echo "make reproduce       Rebuild the full statistical analysis (CPU)"
	@echo "make verify-history  Compare published source archives to the original Git objects"
	@echo "make publish FONTS=DIR  Render documents, figures and workbook under build/"
	@echo "make check-release   Inspect committed PDFs, DOCX files and Excel workbook"
	@echo "make check-supplement  Verify supplementary inputs, chain queries and paired statistics (CPU)"
	@echo "make supplement-pack   Build the standalone four-GPU source bundle under build/"
	@echo "Chapter 4 checks live in ../ch4; run: make -C ../ch4 check"

check-supplement:
	cd $(HERE) && python3 -B experiments/supplement.py check
	cd $(HERE) && python3 -B tests/check_supplement.py

supplement-pack: check-supplement
	cd $(HERE) && python3 -B experiments/supplement_pack.py

check-chapter4:
	cd $(CH4) && python3 -B code/verification/history_tiles.py
	cd $(CH4) && python3 -B code/verification/verify_ranges.py code/verification/区间实测

tables:
	cd $(HERE) && python3 -B analysis/diagnostics/audit_compact.py
	cd $(HERE) && python3 -B analysis/validation/audit_tables.py
	cd $(HERE) && python3 -B analysis/baselines/major_tables.py
	cd $(HERE) && python3 -B analysis/diagnostics/paper_tables.py
	cd $(HERE) && python3 -B analysis/validation/results_tables.py
	cd $(HERE) && python3 -B ../tools/paper/manuscript.py --check

check:
	cd $(HERE) && python3 -B tests/repository.py
	cd $(HERE) && bash tests/check_cpu.sh
	cd $(HERE) && python3 -B analysis/baselines/major_archive.py
	cd $(HERE) && python3 -B analysis/validation/verify_run.py

reproduce: check
	cd $(HERE) && python3 -B analysis/validation/verify_run.py --deep
	cd $(HERE) && python3 -B analysis/validation/analyze.py
	cd $(HERE) && python3 -B analysis/diagnostics/reduce_evidence.py --deep
	cd $(HERE) && python3 -B analysis/diagnostics/split_checks.py
	@work=$$(mktemp -d); trap 'rm -rf -- "$$work"' EXIT; \
	    cd $(HERE) && python3 -B analysis/baselines/major_recompute.py "$$work/reduced"
	@echo "All archived measurements and derived results agree."

verify-history:
	cd $(HERE) && python3 -B experiments/sources.py

publish: tables
	@test -n "$(FONTS)" || { echo "Set FONTS to the directory containing sans.otf and serif.otf"; exit 1; }
	cd $(HERE) && python3 -B ../tools/paper/build.py --fonts "$(FONTS)" --out build

check-release:
	cd $(HERE) && python3 -B ../tools/check_release.py
