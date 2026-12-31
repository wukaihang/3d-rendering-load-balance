SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

HERE := $(CURDIR)
.PHONY: help check

help:
	@echo "make check  Verify Chapter 4 history checks and four-GPU records (CPU)"

check:
	cd $(HERE) && python3 -B code/verification/history_tiles.py
	cd $(HERE) && python3 -B code/verification/verify_ranges.py code/verification/区间实测
