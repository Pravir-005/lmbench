import subprocess
import sys

import lmbench


def test_python_dash_m_works():
    r = subprocess.run([sys.executable, "-m", "lmbench", "--version"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "lmbench" in r.stdout


def test_version_is_a_real_version():
    assert lmbench.__version__ and lmbench.__version__ != "0.0.0+unknown"
