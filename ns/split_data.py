import os
import zipfile

import numpy as np
import h5py
from scipy.io import savemat

HERE = os.path.dirname(os.path.abspath(__file__))


def split_mat_file(input_file, out_dir, parts=10):
    # Load the .mat file using h5py
    with h5py.File(input_file, 'r') as f:
        # Assuming that the main data is stored under a top-level key
        data_key = list(f.keys())[0]
        data = np.array(f[data_key])

    chunk_dir = os.path.join(out_dir, 'chunk')
    parts_dir = os.path.join(out_dir, 'parts')
    os.makedirs(chunk_dir, exist_ok=True)
    os.makedirs(parts_dir, exist_ok=True)

    # Record shape/dtype so the merge can restore the array exactly
    np.save(os.path.join(parts_dir, 'meta.npy'),
            np.array([data.dtype.str, str(data.shape)], dtype=object),
            allow_pickle=True)

    # Convert to byte array for splitting
    data_bytes = data.tobytes()
    data_length = len(data_bytes)

    # Calculate chunk size
    chunk_size = data_length // parts
    chunks = [data_bytes[i * chunk_size: (i + 1) * chunk_size] for i in range(parts - 1)]
    chunks.append(data_bytes[(parts - 1) * chunk_size:])  # Last chunk gets any remainder

    # Create separate zip files for each chunk
    for i, chunk in enumerate(chunks):
        chunk_file = os.path.join(chunk_dir, f'chunk_{i + 1}.bin')
        with open(chunk_file, 'wb') as f:
            f.write(chunk)

        zip_filename = os.path.join(parts_dir, f'part_{i + 1}.zip')
        with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # arcname keeps the archive path relative so extraction is portable
            zipf.write(chunk_file, arcname=f'chunk_{i + 1}.bin')

        os.remove(chunk_file)  # Clean up temporary binary chunk file


def merge_chunks(parts_dir=HERE, parts=10):
    """Concatenate part_1..part_N.zip back into one contiguous byte array."""
    chunks = []
    for i in range(parts):
        zip_filename = os.path.join(parts_dir, f'part_{i + 1}.zip')
        with zipfile.ZipFile(zip_filename, 'r') as zipf:
            # The chunk may be stored under its original absolute-ish path,
            # so locate it by basename instead of assuming the name.
            names = [n for n in zipf.namelist() if not n.endswith('/')]
            if len(names) != 1:
                raise ValueError(f'{zip_filename}: expected 1 member, got {names}')
            with zipf.open(names[0]) as f:
                chunks.append(f.read())
        print(f'part_{i + 1}.zip -> {names[0]} ({len(chunks[-1])} bytes)')

    return b''.join(chunks)


# Verified against the byte stream: the parts hold little-endian float32
# (not float64 -- reading as f8 gives values ~1e-9, pure garbage).
# 81,920,000 bytes / 4 = 20,480,000 = 5000 * 64 * 64.
#
# h5py reads a MATLAB array with its axes reversed, so the raw stream is
# (x, y, sample) in C order. Reshaping that way -- equivalently (sample, x, y)
# in Fortran order -- gives smooth periodic fields (|diff|/std ~= 0.10);
# the naive C-order (5000, 64, 64) gives ~1.13, i.e. noise.
DTYPE = np.dtype('<f4')
SHAPE = (5000, 64, 64)  # (sample, x, y), read in Fortran order


def merge_chunks_into_mat(output_file, parts_dir=HERE, parts=10,
                          dtype=DTYPE, shape=SHAPE, var_name='u'):
    data_bytes = merge_chunks(parts_dir, parts)
    print(f'total {len(data_bytes)} bytes')

    data = np.frombuffer(data_bytes, dtype=dtype)
    if shape is not None:
        expected = int(np.prod(shape))
        if data.size != expected:
            raise ValueError(f'{data.size} values do not fit shape {shape} ({expected})')
        # order='F' undoes the h5py axis reversal, restoring (sample, x, y)
        data = data.reshape(shape, order='F')
    print(f'array {data.shape} {data.dtype}')

    savemat(output_file, {var_name: data}, do_compression=True)
    print(f'wrote {output_file}')
    return data


if __name__ == '__main__':
    output_file = os.path.join(HERE, 'ns.mat')
    merge_chunks_into_mat(output_file)
