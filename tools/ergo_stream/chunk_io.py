"""Bounded host I/O around a single GPU compute thread."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter


def process_chunks(
    plans, completed, src, dst, compute, routes, commit, *, overlap=True, release=None
):
    """Only the writer touches output files. Never reuse either host buffer while busy."""
    pending = [i for i in range(len(plans)) if i not in completed]
    waits = {"read": 0.0, "write": 0.0}
    if not pending:
        return waits

    def read(i):
        p = plans[i]
        src.prefetch(p["a"], p["z"])

    def write(i, result):
        a, z = plans[i]["a"], plans[i]["z"]
        dst.persist(a, z)
        if result is not None:
            for arr, part in zip(routes, result, strict=True):
                arr[a:z] = part
                arr.flush()
        dst.sync()
        commit(i)

    def wait(future, kind):
        if future is not None:
            start = perf_counter()
            future.result()
            waits[kind] += perf_counter() - start

    # Synchronous mode uses the same buffers and commit sequence for A/B tests.
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="state-io") as pool:
        reader = pool.submit(read, pending[0]) if overlap else None
        writer = None
        for pos, i in enumerate(pending):
            p = plans[i]
            if not overlap:
                start = perf_counter()
                read(i)
                waits["read"] += perf_counter() - start
            wait(reader, "read")
            # Blocking H2D copy frees src.buf for the next read.
            h = src.upload(p["z"] - p["a"])
            if overlap and pos + 1 < len(pending):
                reader = pool.submit(read, pending[pos + 1])
            result = compute(i, p, h)
            wait(writer, "write")
            # Blocking D2H copy. Workers only see host memory and never issue CUDA calls.
            dst.stage(h)
            del h
            if overlap:
                writer = pool.submit(write, i, result)
            else:
                start = perf_counter()
                write(i, result)
                waits["write"] += perf_counter() - start
            if release is not None:
                release()
        wait(writer, "write")
    return waits
