import os
import re
import glob


def ensure_dir(filename):
    dirname = os.path.dirname(filename)
    if dirname:
        try:
            os.makedirs(dirname)
        except OSError:
            pass


def find_matching_file(directory, base_filename, extension):
    pattern = re.compile(f"{base_filename}_Continued(\d+){extension}")

    all_files = glob.glob(os.path.join(directory, f"{base_filename}*{extension}"))

    best_match = None
    best_iters = -1

    for filepath in all_files:
        filename = os.path.basename(filepath)

        match = pattern.match(filename)
        if match:
            completed_iters = int(match.group(1))
            if completed_iters > best_iters:
                best_match = filepath
                best_iters = completed_iters
        elif best_match is None and f"{base_filename}{extension}" == filename:
            best_match = filepath

    best_match_name = None
    if best_match is not None:
        best_match_name = os.path.splitext(os.path.basename(best_match))[0]
    return best_match, best_match_name
