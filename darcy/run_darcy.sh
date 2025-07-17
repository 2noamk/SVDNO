#!/bin/bash
mkdir -p /u/noamkoren/SVDNO/log_files

for i in 2 3 5 6 7 8 9; do
  logfile="/u/noamkoren/SVDNO/log_files/darcy_2d_${i}.txt"
  echo "Submitting job with kernel_layers=${i}"

  bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
    -o "$logfile" \
    python -u /u/noamkoren/SVDNO/darcy/svd2d_darcy_2d.py \
      --kernel_layers "$i" 
done
echo "All jobs submitted."
