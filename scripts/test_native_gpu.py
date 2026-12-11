"""Cross-process exclusion and crash recovery for the native GPU lease."""
from pathlib import Path
import subprocess
import sys
import unittest

from native_gpu import gpu_lease

ROOT = Path(__file__).resolve().parent


@unittest.skipUnless(sys.platform == 'win32', 'Windows native worker lock')
class GPULeaseTests(unittest.TestCase):
    def child(self):
        return subprocess.run([sys.executable, '-c',
            "from native_gpu import gpu_lease\ntry:\n with gpu_lease(timeout=.2): print('acquired')\nexcept TimeoutError: print('busy')"],
            cwd=ROOT, capture_output=True, text=True, check=True, timeout=5).stdout.strip()

    def test_processes_are_exclusive(self):
        with gpu_lease():
            self.assertEqual(self.child(), 'busy')
        self.assertEqual(self.child(), 'acquired')

    def test_process_exit_releases_the_lease(self):
        child = subprocess.Popen([sys.executable, '-u', '-c',
            "from native_gpu import gpu_lease\nimport time\nwith gpu_lease():\n print('entered',flush=True)\n time.sleep(30)"],
            cwd=ROOT, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), 'entered')
        finally:
            child.terminate()
            child.wait(timeout=5)
            child.stdout.close()
        self.assertEqual(self.child(), 'acquired')


if __name__ == '__main__':
    unittest.main()
