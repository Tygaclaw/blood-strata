#!/bin/sh
# Compares the Blood port with the original Strata, byte for byte.
#   parity/check.sh          20,000 rounds of random machines, profiles and caches
#   parity/check.sh bench    the speed of both
# Needs blood, git and clang++. The original is fetched once, into .parity/.
set -eu
cd "$(dirname "$0")/.."
root=$PWD
commit=464a7bde8c67caf98a65a971fa8bc9856720941c   # Strata 0.2.44, engine 0.1.96
work=$root/.parity
up=$work/strata
mkdir -p "$work"

if [ ! -e "$up/engine/include/strata/plan/plan.hpp" ]; then
    git init -q "$up"
    git -C "$up" sparse-checkout set engine/include/strata engine/src/core
    git -C "$up" fetch -q --depth 1 --filter=blob:none https://github.com/Niko1221/Strata "$commit"
    git -C "$up" checkout -q FETCH_HEAD
fi

# The same CPU target as Blood's default, and the same compiler family.
clang++ -std=c++20 -O3 -march=x86-64-v3 -DSTRATA_GPU_METAL \
    -Iparity/stub -I"$up/engine/include" \
    parity/reference.cpp "$up/engine/src/core/expert_cache.cpp" "$up/engine/src/core/vmm.cpp" \
    -o "$work/reference"
blood build strata.parity.main -o "$work/parity"

if [ "${1:-}" = bench ]; then
    for i in 1 2 3 4 5; do
        "$work/reference" bench > "$work/cpp.$i"
        "$work/parity" bench > "$work/blood.$i"
    done
    # The median of five alternating runs.
    printf '%-40s %14s %14s\n' 'ns per operation' 'C++' 'Blood'
    cut -f1 "$work/cpp.1" | while IFS= read -r name; do
        median() { grep -hF "$name	" "$work/$1".? | cut -f2 | sort -n | sed -n 3p; }
        printf '%-40s %14s %14s\n' "$name" "$(median cpp)" "$(median blood)"
    done
    exit 0
fi

failed=0
for seed in 1 2 3 4; do
    for side in reference parity; do
        dir=$work/$side.$seed
        mkdir -p "$dir"
        (cd "$dir" && "$work/$side" cases "$seed" 5000 > out.txt)
    done
    if cmp "$work/reference.$seed/out.txt" "$work/parity.$seed/out.txt"; then
        echo "seed $seed: $(wc -l < "$work/parity.$seed/out.txt") lines identical"
    else
        failed=1
    fi
done
exit $failed
