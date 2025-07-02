#!/bin/bash
mkdir -p /u/noamkoren/SVDNO/log_files

for i in 9 10; do
  for l in 2 3 4 5 6; do
    for k_exp in 8 9 10; do
      for j_exp in 8 9 10; do
        k=$((1 << k_exp))
        j=$((1 << j_exp))
        logfile="/u/noamkoren/SVDNO/log_files/dr1_${i}_${l}_${k}_${j}.txt"
        echo "Submitting job with num_eigenfunc=${i}, N_H=${l}, H=${k}, lifting_dim=${j}"

        bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
          -o "$logfile" \
          python -u /u/noamkoren/SVDNO/dr/svd1d_dr.py \
            --num_eigenfunc "$i" \
            --N_H "$l" \
            --H "$k" \
            --lifting_dim "$j"
      done
    done
  done
done
echo "All jobs submitted."
