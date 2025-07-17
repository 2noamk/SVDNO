#!/bin/bash
mkdir -p /u/noamkoren/SVDNO/log_files

for rand in 0 1 2 3 4 5; do
  logfile=" /u/noamkoren/SVDNO/baselines/uno/dr1_uno.txt"
  bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
    -o "$logfile" \
    python -u /u/noamkoren/SVDNO/dr/uno1d_dr.py\
      --random_seed "$rand"
done
echo "All jobs submitted."

