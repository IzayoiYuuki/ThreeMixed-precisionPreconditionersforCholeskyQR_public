#!/usr/bin/env bash

set -eo pipefail

module load nvhpc

make clean
make

for i in {0..15}; do
    cond="1e${i}"
    # [m n kappa max_sweeps shift cuda_device mp_shift sketch_rows sketch_seed repeat mode]
    ./tests/test_MPQR_all.exe 1000000 100 "$cond" 5 1e-14 0 1e-6 200 0 1 3
done | awk 'NR == 1 || $0 !~ /^RecordType,/' > out_fig1_5iter.csv

for n in 100 500 1000; do
    ./tests/test_fig2_condhist.exe 1000000 "$n" 1e15 0
done | awk 'NR == 1 || $0 !~ /^RecordType,/' > out_fig2_condhist.csv

make clean
make GETTIME=1

# [m n kappa max_sweeps shift cuda_device mp_shift sketch_rows sketch_seed repeat mode]
./tests/test_MPQR_all.exe 1000000 100 1e15 5 1e-14 0 1e-6 200 0 5 3 > out_fig34_timebar.csv
