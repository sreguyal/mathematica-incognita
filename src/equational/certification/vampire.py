"""Certification — vampire."""

from __future__ import annotations

import os
import subprocess
import tempfile


def run_vampire_proof(problem: str, time_limit: int, *, mode: str = "casc") -> str:
    """Run Vampire with proof output and return combined process output."""

    executable = os.environ.get("VAMPIRE_BIN") or "vampire"
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".p",
        delete=False,
    ) as handle:
        handle.write(problem)
        filename = handle.name
    try:
        result = subprocess.run(
            [
                executable,
                "--mode",
                mode,
                "--cores",
                "1",
                "--time_limit",
                str(time_limit),
                "--proof",
                "on",
                "--statistics",
                "full",
                filename,
            ],
            capture_output=True,
            text=True,
            timeout=time_limit + 5,
            check=False,
        )
        return result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Vampire executable {executable!r} was not found. "
            "Put vampire on PATH or set VAMPIRE_BIN to the executable path."
        ) from exc
    finally:
        try:
            os.unlink(filename)
        except OSError:
            pass


def szs_status(output: str) -> str:
    """Extract the status token from a Vampire SZS status line."""

    for line in output.splitlines():
        if "SZS status" not in line:
            continue
        tokens = line.split()
        try:
            index = tokens.index("status")
        except ValueError:
            continue
        if index + 1 < len(tokens):
            return tokens[index + 1]
    return "Unknown"
