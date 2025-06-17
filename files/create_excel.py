import re
import glob
import pandas as pd

# Constants
LEARNING_RATE = 0.001
LOSS_TYPE = "L2"
RANDOM_SEED = 0
GAMMA = 0.5
STEP_SIZE = 100

def parse_filename(fname, data):
    # Expect e.g. burgers_2_3_32_32_gelu.txt or similar
    pattern = rf'{re.escape(data)}_(\d+)_(\d+)_(\d+)_(\d+)_(\w+)\.txt$'
    m = re.match(pattern, fname)
    if not m:
        return None
    i, l, k, j, mlp = m.groups()
    return {
        "num_eigenfunc": int(i),
        "N_H": int(l),
        "H": int(k),
        "lifting_dim": int(j),
        "mlp_type": mlp
    }


def parse_contents(path):
    last_test_loss = last_test_orn = None
    max_epoch = -1
    mean_error = orn_error = None

    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            m = re.match(r'Epoch-(\d+),\s*(.*)', line)
            if m:
                epoch = int(m.group(1))
                rest = m.group(2)
                if epoch >= max_epoch:
                    max_epoch = epoch
                    parts = dict(re.findall(r'([\w\-]+)-([0-9.]+)(?=,|$)', rest))
                    last_test_loss_str = parts.get("Test-L2") or parts.get("TestL2")
                    last_test_orn_str = parts.get("Test-orn") or parts.get("Testorn")

                    last_test_loss = float(last_test_loss_str) if last_test_loss_str is not None else None
                    last_test_orn = float(last_test_orn_str) if last_test_orn_str is not None else None


            elif line.startswith("Mean Error:"):
                mean_error = float(line.split(":")[1])
            elif line.startswith("Orn Error:"):
                orn_error = float(line.split(":")[1])

    return max_epoch, mean_error, orn_error, last_test_loss, last_test_orn


def collect_all_logs(data):
    logdir = "/u/noamkoren/SiNO/log_files"
    out_xlsx = f"/u/noamkoren/SiNO/results/{data}_svd_log_mid.xlsx"
    rows = []
    for path in glob.glob(f"{logdir}/{data}_*.txt"):
        fn = path.split("/")[-1]
        meta = parse_filename(fn, data)
        if meta is None:
            continue
        epoch, mean_err, orn_err, last_loss, last_orn = parse_contents(path)

        
        rows.append({
            **meta,
            "Mean Error (%)": mean_err,
            "ORN Error (%)": orn_err,
            "last_test_loss": last_loss,
            "last_test_orn": last_orn,
            "epoch": epoch,
            "learning_rate": LEARNING_RATE,
            "loss_type": LOSS_TYPE,
            "random_seed": RANDOM_SEED,
            "gamma": GAMMA,
            "step_size": STEP_SIZE
        })
    
    df = pd.DataFrame(rows, columns=[
    "num_eigenfunc", "H", "N_H", "lifting_dim", "learning_rate", "loss_type",
    "Mean Error (%)", "ORN Error (%)", "random_seed", "last_test_loss", "last_test_orn",
    "gamma", "step_size", "mlp_type", "epoch"  # <-- added "epoch" here
    ])

    df.to_excel(out_xlsx, index=False)
    print(f"Saved summary with {len(df)} entries to {out_xlsx}")

if __name__ == "__main__":
    collect_all_logs(data="naca")
