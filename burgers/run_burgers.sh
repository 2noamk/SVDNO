#!/usr/bin/env bash
mkdir -p /u/noamkoren/SVDNO/log_files

for i in 2 3 5 7; do # {2..9}
  for l in 6 7 8 9; do # {2..9}
    for k_exp in 5 8; do #  {5..9}
      for j_exp in 5 8; do # {5..9}
        for mlp in conv; do #lstm
          k=$((1 << k_exp))   # H
          j=$((1 << j_exp))   # lifting_dim

          logfile="/u/noamkoren/SVDNO/log_files/burgers_${i}_${l}_${k}_${j}_${mlp}.txt"
          echo "Submitting job with num_eigenfunc=${i}, N_H=${l}, H=${k}, lifting_dim=${j}, mlp_type=${mlp}"
          echo "Log  → ${logfile}"

          bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
               -o "$logfile" \
               python -u /u/noamkoren/SVDNO/burgers/svd1d_Burgers.py \
                 --num_eigenfunc "$i" \
                 --N_H "$l" \
                 --H "$k" \
                 --lifting_dim "$j" \
                 --mlp_type "$mlp"
        done
      done
    done
  done
done

echo "All jobs submitted."
