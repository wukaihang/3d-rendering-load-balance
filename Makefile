SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export PYTHONOPTIMIZE :=
export MPLBACKEND := Agg

.PHONY: help check check-chapter4 tables reproduce verify-history publish check-release check-supplement supplement-pack

help:
	@echo "make check           Verify inputs, sources, tables and manuscript (CPU)"
	@echo "make check-chapter4  Verify Chapter 4 source hashes and four-GPU records (CPU)"
	@echo "make reproduce       Rebuild the full statistical analysis (CPU)"
	@echo "make verify-history  Compare published source archives to the original Git objects"
	@echo "make publish FONTS=DIR  Render documents, figures and workbook under build/"
	@echo "make check-release   Inspect committed PDFs, DOCX files and Excel workbook"
	@echo "make check-supplement  Verify supplementary inputs, chain queries and paired statistics (CPU)"
	@echo "make supplement-pack   Build the standalone four-GPU source bundle under build/"

check-supplement:
	python3 -B experiments/supplement.py check
	python3 -B tests/check_supplement.py

supplement-pack: check-supplement
	python3 -B experiments/supplement_pack.py

check-chapter4:
	python3 -B docs/literature/第四章/验证/history_tiles.py
	python3 -B docs/literature/第四章/验证/verify_ranges.py docs/literature/第四章/验证/区间实测

tables:
	python3 -B analysis/diagnostics/audit_compact.py
	python3 -B analysis/validation/audit_tables.py
	python3 -B analysis/baselines/major_tables.py
	python3 -B analysis/diagnostics/paper_tables.py
	python3 -B analysis/validation/results_tables.py
	python3 -B tools/paper/manuscript.py --check

check: tables check-chapter4
	python3 -B tests/repository.py
	bash tests/check_cpu.sh
	python3 -B analysis/baselines/major_archive.py
	python3 -B analysis/validation/verify_run.py

reproduce: check
	python3 -B analysis/validation/verify_run.py --deep
	python3 -B analysis/validation/analyze.py
	python3 -B analysis/diagnostics/reduce_evidence.py --deep
	python3 -B analysis/diagnostics/split_checks.py
	@work=$$(mktemp -d); trap 'rm -rf -- "$$work"' EXIT; \
	    python3 -B analysis/baselines/major_recompute.py "$$work/reduced"
	@echo "All archived measurements and derived results agree."

verify-history:
	python3 -B experiments/sources.py

publish: tables
	@test -n "$(FONTS)" || { echo "Set FONTS to the directory containing sans.otf and serif.otf"; exit 1; }
	python3 -B tools/paper/build.py --fonts "$(FONTS)" --out build

check-release:
	python3 -B tools/check_release.py
