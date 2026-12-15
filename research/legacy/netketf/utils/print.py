def mpi_print(*args, **kwargs):
    try:
        from mpi4py import MPI

        if MPI.COMM_WORLD.Get_rank() == 0:
            print(*args, **kwargs)
    except ImportError:
        print(*args, **kwargs)
