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

            gamma_idx=$(printf '%d' "$(echo "$gamma * 10" | bc -l)")
            logfile="/u/noamkoren/SiNO/log_files/ac${i}${l}${k}${j}${gamma_idx}${step_size}.txt"
            echo "Submitting job with num_eigenfunc=${i}, N_H=${l}, H=${k}, lifting_dim=${j}, gamma=${gamma_idx}, step_size=${step_size}"
            echo "${logfile}"

            bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
              -o "$logfile" \
              python -u /u/noamkoren/SiNO/allen_cahn/svd2d_ac.py \
                --gamma "$gamma_idx" \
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
