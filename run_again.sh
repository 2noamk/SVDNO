#!/bin/bash
data=darcy
dim=2

log_dir="/u/noamkoren/SiNO/log_files"
script_path="/u/noamkoren/SiNO/$data/svd${dim}d_$data.py"

for file in "$log_dir"/$data*.txt; do
  if (grep -q "Terminated" "$file" || grep -q "killed" "$file" ) && ! grep -q "Successfully completed" "$file"; then
    filename=$(basename "$file" .txt)
    param_str=${filename#$data}

    # Parse num_eigenfunc
    first_digit="${param_str:0:1}"
    if [[ "$first_digit" == "1" ]]; then
      num_eigenfunc=10
      param_str=${param_str:2}  # Remove the first two digits for the "10" case
    else
      num_eigenfunc=$first_digit
      param_str=${param_str:1}  # Remove just the first digit
    fi

    # Extract N_H (next digit)
    N_H="${param_str:0:1}"
    param_str=${param_str:1}  # Remove first digit for next extraction

    # Extract k (next digit after N_H)
    k="${param_str:0:1}"
    param_str=${param_str:1}  # Remove k digit for next extraction

    # Determine H based on k
    if [[ "$k" -eq 2 ]]; then
      H=256
      param_str=${param_str:2}  # Remove only one digit
    elif [[ "$k" -eq 3 ]]; then
      H=32
      param_str=${param_str:1}  # Remove only one digit
    elif [[ "$k" -eq 6 ]]; then
      H=64
      param_str=${param_str:1}  # Remove only one digit
    elif [[ "$k" -eq 5 ]]; then
      H=512
      param_str=${param_str:2}  # Remove only one digit
    elif [[ "$k" -eq 1 ]]; then
      n="${param_str:0:1}"
      if [[ "$n" -eq 6 ]]; then
        H=16
        param_str=${param_str:1}  # Remove only one digit
      elif [[ "$n" -eq 2 ]]; then
        H=128
        param_str=${param_str:2}  # Remove only one digit
      fi
    fi

    # Extract j (next digit after k)
    j="${param_str:0:1}"
    param_str=${param_str:1}  # Remove j digit for next extraction

    # Determine lifting_dim based on j

    # Determine H based on k
    if [[ "$j" -eq 2 ]]; then
      lifting_dim=256
      param_str=${param_str:2}  # Remove only one digit
    elif [[ "$j" -eq 3 ]]; then
      lifting_dim=32
      param_str=${param_str:1}  # Remove only one digit
    elif [[ "$j" -eq 6 ]]; then
      lifting_dim=64
      param_str=${param_str:1}  # Remove only one digit
    elif [[ "$j" -eq 5 ]]; then
      lifting_dim=512
      param_str=${param_str:1}  # Remove only one digit
    elif [[ "$j" -eq 1 ]]; then
      n="${param_str:0:1}"
      if [[ "$n" -eq 6 ]]; then
        lifting_dim=16
        param_str=${param_str:1}  # Remove only one digit
      elif [[ "$n" -eq 2 ]]; then
        lifting_dim=128
        param_str=${param_str:1}  # Remove only one digit
      fi
    fi

    echo "Resubmitting job from $file -> num_eigenfunc=$num_eigenfunc, N_H=$N_H, H=$H, lifting_dim=$lifting_dim"

    bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 \
      -o "$file" \
      python -u "$script_path" \/u/noamkoren/SiNO/run_again.sh
        --num_eigenfunc "$num_eigenfunc" \
        --N_H "$N_H" \
        --H "$H" \
        --lifting_dim "$lifting_dim"
    fi
done

echo "Resubmission of failed jobs complete."
