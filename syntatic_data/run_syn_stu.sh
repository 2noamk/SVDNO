#!/bin/bash
mkdir -p /u/noamkoren/SVDNO/log_files
for d in 1 5 10 12 15 24 48 128; do
  for k in 1 2 3 4 5 6; do
    for e in 1 4 8 16 24; do
      for lr in 0.0001 0.001; do
        for s in 25 50 100; do
          for gamma in 0.1 0.5 0.9; do
            logfile="/u/noamkoren/SVDNO/log_files/syn_stu_${e}_${d}_${k}_${lr}_${s}_${gamma}.txt"
            echo "Submitting job syn_stu_${e}_${d}_${k}"

            bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
              -o "$logfile" \
              python -u /u/noamkoren/SVDNO/syntatic_data/stu_syntatic.py \
                --num_eigenfunc "$e"\
                --lifting_dim "$d"\
                --kernel_layers "$k"\
                --learning_rate "$lr"\
                --step_size "$s"\
                --gamma "$gamma"
          done
        done     
      done
    done
  done     
done
echo "All jobs submitted."
