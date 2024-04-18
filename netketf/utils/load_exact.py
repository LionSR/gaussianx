import mat4py
import numpy as np
import h5py
import os


def load_data_from_matlab(filename):
    data = mat4py.loadmat(filename)
    data_exact = data["data"]
    return data_exact


def load_data_from_hdf5(filename):
    if not os.path.exists(filename):
        return None

    data_exact = {}
    with h5py.File(filename, "r") as f:
        for key in f.keys():
            value = f[key][()]
            if isinstance(value, np.ndarray):
                if value.shape == (1,):
                    data_exact[key] = value.item()
                elif len(value.shape) == 2 and value.shape[1] == 1:
                    data_exact[key] = np.squeeze(value)
                else:
                    data_exact[key] = value
            else:
                data_exact[key] = value

    return data_exact
