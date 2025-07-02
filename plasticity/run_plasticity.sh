#!/bin/bash
mkdir -p /u/noamkoren/SVDNO/log_files

for i in {3..10}; do
  for l in {2..9}; do
    for k_exp in {5..9}; do
      for j_exp in {5..9}; do
        k=$((1 << k_exp))
        j=$((1 << j_exp))
        logfile="/u/noamkoren/SVDNO/log_files/plasticity${i}${l}${k}${j}.txt"
        echo "Submitting job with num_eigenfunc=${i}, N_H=${l}, H=${k}, lifting_dim=${j}"

        bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
          -o "$logfile" \
          python -u /u/noamkoren/SVDNO/plasticity/svd3d_plasticity.py \
            --num_eigenfunc "$i" \
            --N_H "$l" \
            --H "$k" \
            --lifting_dim "$j"
      done
    done
  done
done
echo "All jobs submitted."

