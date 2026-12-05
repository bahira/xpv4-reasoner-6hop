#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-reasoner-6hop
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_reasoner_6hop.c -o /tmp/rs_rel -lm
echo "==== 1M, beta=3.5 ===="
BETA=3.5 OMP_NUM_THREADS=2 /tmp/rs_rel | grep -E 'Hop|TOTAL'
echo "==== 1M, beta=5.5 ===="
BETA=5.5 OMP_NUM_THREADS=2 /tmp/rs_rel | grep -E 'Hop|TOTAL'
