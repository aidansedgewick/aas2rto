"""
Process pools with an explicit start method.

Linux defaults to 'fork' up to Python 3.13. Forking a process that already has
other threads (eg. pyarrow's jemalloc thread, Kafka clients) can leave a lock
held for good in the child, so the worker hangs; Python 3.12+ warns about it.
'forkserver' (the Linux default from 3.14) forks workers from a clean,
single-threaded server process. 'spawn' where forkserver isn't available.

Workers re-import modules instead of inheriting the parent's memory, so:
  - functions sent to a pool must be importable at module level (no lambdas
    or closures; callable class instances are fine),
  - state set up at runtime in the parent is not inherited,
  - changes a worker makes to the objects it's sent are not seen by the parent.
"""

import multiprocessing
from multiprocessing.context import BaseContext
from multiprocessing.pool import Pool
from typing import Callable

# Imported once by the forkserver, so each new worker forks with them loaded
# (~2 s to start the first pool, ~0.05 s for later ones, vs ~3.5 s for every
# pool without preloading). '__main__' preloads the user's script imports.
FORKSERVER_PRELOAD_MODULES = [
    "__main__",
    "aas2rto.modeling.modeling_manager",
    "aas2rto.plotting.plotting_manager",
]


def get_process_pool_context() -> BaseContext:
    if "forkserver" in multiprocessing.get_all_start_methods():
        context = multiprocessing.get_context("forkserver")
        # Only takes effect before the forkserver first starts; safe to repeat.
        context.set_forkserver_preload(FORKSERVER_PRELOAD_MODULES)
        return context
    return multiprocessing.get_context("spawn")


def create_process_pool(
    nworkers: int,
    initializer: Callable = None,
    initargs: tuple = (),
    maxtasksperchild: int = None,
) -> Pool:
    context = get_process_pool_context()
    return context.Pool(
        nworkers,
        initializer=initializer,
        initargs=initargs,
        maxtasksperchild=maxtasksperchild,
    )
