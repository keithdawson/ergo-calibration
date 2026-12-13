"""Deterministic CPU tests for state-buffer ownership and ordered checkpointing."""

import unittest
from threading import Event, get_ident
import numpy as np
from tools.ergo_stream.chunk_io import process_chunks


class Buffer:
    def __init__(self):
        self.file = np.arange(10)
        self.buf = np.zeros(4, dtype=int)
        self.synced = False

    def prefetch(self, a, z):
        self.buf[: z - a] = self.file[a:z]

    def upload(self, n):
        return self.buf[:n].copy()

    def stage(self, x):
        self.buf[: len(x)] = x
        self.synced = False

    def persist(self, a, z):
        self.file[a:z] = self.buf[: z - a]

    def sync(self):
        self.synced = True

    def __setitem__(self, key, value):
        self.file[key] = value

    flush = sync


class Pipeline(unittest.TestCase):
    plans = [dict(a=a, z=z) for a, z in [(0, 3), (3, 7), (7, 9), (9, 10)]]

    def setUp(self):
        self.src, self.dst, self.route = Buffer(), Buffer(), Buffer()
        self.done = []
        self.main = get_ident()

    def compute(self, i, plan, x):
        self.assertEqual(get_ident(), self.main)
        x += 100
        return (x * 2,)

    def commit(self, i):
        self.assertTrue(self.dst.synced and self.route.synced)
        self.done.append(i)

    def execute(self, **kwargs):
        return process_chunks(
            self.plans,
            self.done,
            self.src,
            self.dst,
            self.compute,
            [self.route],
            self.commit,
            **kwargs,
        )

    def check_output(self):
        self.assertEqual(self.done, [0, 1, 2, 3])
        np.testing.assert_array_equal(self.src.file, np.arange(10))
        np.testing.assert_array_equal(self.dst.file, np.arange(10) + 100)
        np.testing.assert_array_equal(self.route.file, 2 * (np.arange(10) + 100))

    def test_overlap(self):
        reading, writing, release = Event(), Event(), Event()

        def block(event):
            self.assertNotEqual(get_ident(), self.main)
            event.set()
            self.assertTrue(release.wait(5))

        def read(a, z):
            if a == 7:
                block(reading)
            Buffer.prefetch(self.src, a, z)

        def write(a, z):
            if a == 0:
                block(writing)
            Buffer.persist(self.dst, a, z)

        def compute(i, p, h):
            if i == 1:
                try:
                    self.assertTrue(reading.wait(3) and writing.wait(3))
                finally:
                    release.set()
            return Pipeline.compute(self, i, p, h)

        self.src.prefetch, self.dst.persist, self.compute = read, write, compute
        self.execute()
        self.check_output()

    def test_resume_after_failed_sync(self):
        def sync():
            if len(self.done) == 1:
                raise OSError("disk failure")
            Buffer.sync(self.dst)

        self.dst.sync = sync
        with self.assertRaisesRegex(OSError, "disk failure"):
            self.execute()
        self.assertEqual(self.done, [0])
        del self.dst.sync
        self.dst.file[3:7] = -1
        self.execute()
        self.check_output()
        self.execute()
        self.check_output()

    def test_read_failure(self):
        def read(a, z):
            if a == 3:
                raise OSError("truncated")
            Buffer.prefetch(self.src, a, z)

        self.src.prefetch = read
        with self.assertRaisesRegex(OSError, "truncated"):
            self.execute()
        self.assertEqual(self.done, [0])

    def test_sync(self):
        self.execute(overlap=False)
        self.check_output()

    def test_dense_and_noncontiguous_resume(self):
        self.done = [0, 2]
        process_chunks(
            self.plans,
            self.done,
            self.src,
            self.dst,
            lambda i, p, x: x.fill(42),
            [],
            self.done.append,
        )
        self.assertEqual(self.done, [0, 2, 1, 3])
        np.testing.assert_array_equal(self.dst.file, [0, 1, 2, 42, 42, 42, 42, 7, 8, 42])
