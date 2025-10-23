#!/bin/bash
mkdir -p /u/noamkoren/SVDNO/log_files
for e in 5 4 3 2; do
  for d in 128 256 512 32 64 ; do
    for k in 4 5; do
      for lr in 0.1 0.01; do
      logfile="/u/noamkoren/SVDNO/log_files/ac1_sno_${e}_${d}_${k}_${lr}.txt"
      echo "Submitting job ac1_sno_${e}_${d}_${k}_${lr}"

      bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
        -o "$logfile" \
        python -u /u/noamkoren/SVDNO/allen_cahn/sno_ac.py \
          --num_eigenfunc "$e"\
          --lifting_dim "$d"\
          --kernel_layers "$k" \
          --learning_rate "$lr"
      done
    done
  done     
done
echo "All jobs submitted."
