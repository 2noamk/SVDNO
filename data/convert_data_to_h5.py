import h5py
import numpy as np
from scipy.io import loadmat

path = "/u/noamkoren/SVDNO/data"
def convert_burgers_data():

    # Load your data
    data = loadmat(f"{path}/burgers/burgers_data_R10.mat")
    a = data["a"]  # shape: [2048, grid]
    u = data["u"]  # shape: [2048, grid]

    # Save as HDF5
    with h5py.File(f"{path}/burgers/burgers_R10.h5", "w") as f:
        # Expecting [n_samples, t, x]
        f.create_dataset("tensor", data=u[:, None, :].astype(np.float32))  # Make it (n, 1, x)
        f.create_dataset("x-coordinate", data=np.linspace(0, 1, u.shape[1], dtype=np.float32))  # or from original
        f.create_dataset("t-coordinate", data=np.array([0], dtype=np.float32))  # time = 1 frame

        # Optionally store 'a' if needed in your input channel (not required if using only output 'u')


convert_burgers_data()