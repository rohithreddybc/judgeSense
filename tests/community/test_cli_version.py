import subprocess
import sys

from judgesense_community import __version__


def test_version_without_subcommand():
    result = subprocess.run(
        [sys.executable, "-m", "judgesense_community", "--version"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == __version__
    assert result.stderr == ""
