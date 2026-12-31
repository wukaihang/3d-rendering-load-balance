SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

.PHONY: help check check-chapter3 check-chapter4 reproduce verify-history publish check-release check-supplement supplement-pack

help:
	@echo "make check             Run Chapter 3 and Chapter 4 CPU checks"
	@echo "make check-chapter3    Run Chapter 3 checks in ch3/"
	@echo "make check-chapter4    Run Chapter 4 checks in ch4/"
	@echo "make reproduce         Rebuild Chapter 3 statistical analysis"
	@echo "make verify-history    Compare Chapter 3 source archives to original Git objects"
	@echo "make publish FONTS=DIR Render Chapter 3 documents under ch3/build/"
	@echo "make check-release     Inspect Chapter 3 committed release artifacts"
	@echo "make check-supplement  Verify Chapter 3 supplementary inputs and statistics"
	@echo "make supplement-pack   Build Chapter 3 four-GPU source bundle"

check: check-chapter3 check-chapter4

check-chapter3:
	$(MAKE) -C ch3 check

check-chapter4:
	$(MAKE) -C ch4 check

reproduce:
	$(MAKE) -C ch3 reproduce

verify-history:
	$(MAKE) -C ch3 verify-history

publish:
	@test -n "$(FONTS)" || { echo "Set FONTS to the directory containing sans.otf and serif.otf"; exit 1; }
	$(MAKE) -C ch3 publish FONTS="$(FONTS)"

check-release:
	$(MAKE) -C ch3 check-release

check-supplement:
	$(MAKE) -C ch3 check-supplement

supplement-pack:
	$(MAKE) -C ch3 supplement-pack
