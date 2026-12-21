"""Run pytest under the app venv: append Py3.10 site-packages (never prepend), assert NumPy 1.26.4.
The __main__ guard matters: multiprocessing 'spawn' re-imports this file in children on Windows."""
import sys


def main():
    sys.path.append(r"C:/Users/rishr/AppData/Local/Programs/Python/Python310/Lib/site-packages")
    import numpy

    assert numpy.__version__ == "1.26.4", numpy.__version__
    import pytest

    print("numpy", numpy.__version__, "python", sys.version.split()[0], flush=True)
    return pytest.main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
