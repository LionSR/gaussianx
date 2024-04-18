import os
from copy import deepcopy
import h5py
import numpy as np

from .file_ops import ensure_dir
from .misc import get_dtype_reverse


def save_data_vqs_to_hdf5(data_vqs, filename, dir_name="Data_Beta"):
    if data_vqs is None or ("beta" in data_vqs.keys() and len(data_vqs["beta"]) == 0):
        print("No data to save")
        return None

    data = deepcopy(data_vqs)

    # Identify keys with 'Mean' and 'Sigma'
    keys_with_mean_sigma = [
        key for key in data_vqs if isinstance(data_vqs[key], dict) and "Mean" in data_vqs[key].keys() and "Sigma" in data_vqs[key].keys()
    ]

    # Extract the "real" part of the mean and the "Sigma" part for the identified entries
    for key in keys_with_mean_sigma:
        mean_data = data_vqs[key]["Mean"]
        if isinstance(mean_data, dict):
            data[key] = mean_data["real"] if "real" in mean_data else np.real(mean_data)
        else:
            data[key] = mean_data
        data[f"{key}_err"] = data_vqs[key]["Sigma"]

    # Identify keys with 'value'
    keys_with_value = [key for key in data_vqs if isinstance(data_vqs[key], dict) and "value" in data_vqs[key].keys()]

    # Replace the keys with 'value' entries with their values
    for key in keys_with_value:
        data[key] = np.real(data_vqs[key]["value"])

    # Remove 'acceptance' and 'acceptance_diag' from the data dictionary
    keys_to_remove = ["acceptance", "acceptance_diag"]
    for key in keys_to_remove:
        data.pop(key, None)

    # Save the modified data dictionary into an HDF5 file
    if "GS" in filename:
        dir_name = "Data_GS"
    full_filename = f"{dir_name}/{filename}.h5"
    ensure_dir(full_filename)
    with h5py.File(full_filename, "w") as f:
        for key, value in data.items():
            f.create_dataset(key, data=value)


def write_data_to_hdf5(data, attributes, filename, dir_name="Data"):
    try:
        from mpi4py import MPI

        if MPI.COMM_WORLD.Get_rank() != 0:
            return None
    except ImportError:
        pass

    data = deepcopy(data)
    # Determine the full filename
    full_filename = os.path.join(dir_name, filename + ".h5")

    # Open the file in write mode
    with h5py.File(full_filename, "w") as hf:
        # Iterate over the items in the dictionary
        for key, sub_dict in data.items():
            # Create a group for each key
            if hasattr(sub_dict, "to_compound"):
                sub_dict = sub_dict.to_compound()[1]
                group = hf.create_group(key)
                # Iterate over the items in the sub-dictionary
                for sub_key, value in sub_dict.items():
                    # Save each item as a dataset in the group
                    group.create_dataset(sub_key, data=value)
            else:
                hf.create_dataset(key, data=sub_dict)

        # Write attributes to the file
        for key, value in attributes.items():
            if "load_from" in key and value is None:
                value = 0
            elif value is None:
                value = False
            if key == "dtype":
                value = get_dtype_reverse(value)
            hf.attrs[key] = value


# Define a function to handle both groups and datasets
def handle_hdf5_item(item):
    if isinstance(item, h5py.Group):
        return {sub_key: handle_hdf5_item(sub_item) for sub_key, sub_item in item.items()}
    elif isinstance(item, h5py.Dataset):
        return item[()]
    else:
        raise ValueError(f"Unexpected item type: {type(item)}")


def read_data_from_hdf5(filename, dir_name="Data"):
    # Determine the full filename
    full_filename = os.path.join(dir_name, filename + ".h5")

    if os.path.isfile(full_filename) is False:
        print(f"File {full_filename} does not exist")
        return None, None

    # Open the HDF5 file
    with h5py.File(full_filename, "r") as hf:
        # Recover the structure of the HDF5 file
        data = {key: handle_hdf5_item(item) for key, item in hf.items()}

        # Also handle the attributes
        attributes = {}
        for key, value in hf.attrs.items():
            if key == "dtype":
                if "float64" in value:
                    value = np.float64
                elif "float32" in value:
                    value = np.float32
                elif "complex128" in value:
                    value = np.complex128
                elif "complex64" in value:
                    value = np.complex64
            elif "load_from" in key and value == 0:
                value = None
            elif value is False:
                value = None
            attributes[key] = value

    return data, attributes
