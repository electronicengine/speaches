"""Serialize native inference across processes on this 8 GiB workstation."""
from contextlib import contextmanager
from pathlib import Path
import time


@contextmanager
def gpu_lease(timeout=110):
    import msvcrt

    folder = Path(__file__).resolve().parents[1] / '.native-gpu-runtime'
    folder.mkdir(exist_ok=True)
    with (folder / 'gpu.lock').open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        deadline = time.monotonic() + timeout
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Native GPU inference is busy') from None
                time.sleep(0.05)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
