from contextlib import contextmanager
import time

from netketf.utils.print import mpi_print


@contextmanager
def report_time(name):
    start = time.time()
    yield
    end = time.time()
    mpi_print(f"Time needed for {name}: {end-start}")


@contextmanager
def report_time_notebook(func, name):
    # Warmup round
    start_warmup = time.time()
    func()
    end_warmup = time.time()
    warmup_time = end_warmup - start_warmup

    # Timing
    start = time.time()
    func()
    end = time.time()
    actual_time = end - start

    # Convert times to appropriate units
    warmup_time, warmup_unit = convert_time(warmup_time)
    actual_time, actual_unit = convert_time(actual_time)

    print(f"{name}:\n Warmup time = {warmup_time:.2f}{warmup_unit}, Actual time = {actual_time:.2f}{actual_unit}")


def convert_time(time_in_seconds):
    if time_in_seconds < 1e-3:
        return time_in_seconds * 1e6, "µs"
    elif time_in_seconds < 1:
        return time_in_seconds * 1e3, "ms"
    else:
        return time_in_seconds, "s"
