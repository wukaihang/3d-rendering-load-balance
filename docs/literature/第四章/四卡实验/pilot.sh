#!/usr/bin/env bash
# The four-GPU calibration runs once before this sweep.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo 'Usage: bash pilot.sh RUN_DIRECTORY REGIS_DIRECTORY' >&2
    exit 2
fi
entry="$(dirname "$0")/run.py"
chapter4_online() {
    python3 -B "$entry" online "$1" --regis "$2" "${@:3}"
}

# Each plan is a restartable block. All policies within it see an identical schedule.
for seed in 4101 4102 4103 4104 4105; do
    chapter4_online "$1" "$2" --seed "$seed" --cases heavy irregular
    chapter4_online "$1" "$2" --seed "$seed" --cases aligned spread
done

# Diagnostics, distinct from the five paired development schedules.
chapter4_online "$1" "$2" --cases idle brief medium sustained shuffled --policies pin stay move fixed4 credit
chapter4_online "$1" "$2" --cases heavy irregular --budget 2 --policies pin stay move fixed4 credit
chapter4_online "$1" "$2" --users 8 --cases allnew --policies mapped round shortest direct_pin light pin credit
for users in 8 16 64 96 128 160 176; do
    chapter4_online "$1" "$2" --users "$users" --cases spread --policies pin
done
chapter4_online "$1" "$2" --users 64 --cases aligned --policies pin recover_pin stay credit recover_credit light
