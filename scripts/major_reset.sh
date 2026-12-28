#!/usr/bin/env bash
# Historical comparison uses its original matching pair of headers and harness.
# The current renderer has a separate four-level regression in cag_checks.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
exec bash scripts/major_rerun.sh reset "${1:?Dutch models}" "${2:?new result directory}"
