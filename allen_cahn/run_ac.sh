#!/bin/bash
mkdir -p /u/noamkoren/SiNO/log_files

for i in {8..15}; do
  for l in {2..9}; do
    for k_exp in {5..9}; do
      for j_exp in {5..9}; do
        for gamma in 0.1  0.3  0.5  1; do
          for step_size in 10   25   50; do
            k=$((1 << k_exp))
            j=$((1 << j_exp))
            logfile="/u/noamkoren/SiNO/log_files/ac${i}${l}${k}${j}${gamma}${step_size}.txt"
            echo "Submitting job with num_eigenfunc=${i}, N_H=${l}, H=${k}, lifting_dim=${j}, gamma=${gamma}, step_size=${step_size}"

            bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
              -o "$logfile" \
              python -u /u/noamkoren/SiNO/allen_cahn/svd2d_ac.py \
                --gamma "$gamma" \
                --step_size "$step_size" \
                --num_eigenfunc "$i" \
                --N_H "$l" \
                --H "$k" \
                --lifting_dim "$j"
          done
        done
      done
    done
  done
done
echo "All jobs submitted."
