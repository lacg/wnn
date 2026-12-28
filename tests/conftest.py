"""Every test leaves the process environment as it found it.

Many controller tests set WNN_* / ALLIN_* variables that the code under test reads. Without this, one test's run registry
or data folder reaches the tests that run after it (28/12/2026: the CTRL-198 test failed only in a full run)."""

import os

import pytest


@pytest.fixture(autouse=True)
def _environment_restored():
	before = dict(os.environ)
	yield
	if dict(os.environ) != before:
		os.environ.clear()
		os.environ.update(before)
