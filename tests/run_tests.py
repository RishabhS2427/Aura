import subprocess
import sys


def main() -> int:
    """
    Run the complete AURA pytest test suite.
    """

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-v",
    ]

    print("=" * 70)
    print("Running AURA test suite")
    print("=" * 70)

    result = subprocess.run(command)

    print()
    print("=" * 70)

    if result.returncode == 0:
        print("AURA TEST SUITE: PASSED")
    else:
        print("AURA TEST SUITE: FAILED")

    print("=" * 70)

    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())