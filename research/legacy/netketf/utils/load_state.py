import re
import flax

from .file_ops import find_matching_file

from netketf.utils.print import mpi_print as print


def load_latest_variational_state(variational_state, base_filename, dir_name="Data"):
    filepath, _ = find_matching_file(dir_name, base_filename, ".mpack")

    if filepath is not None:
        print(f"File found: {filepath}, continuing from there")
        with open(filepath, "rb") as file:
            variational_state.variables = flax.serialization.from_bytes(variational_state.variables, file.read())

        continued_niters = re.search(r"_Continued(\d+)", filepath)
        total_continued_niters = int(continued_niters.group(1)) if continued_niters else 0
        return total_continued_niters, variational_state
    else:
        print("File does not exist")
        return -1, variational_state
