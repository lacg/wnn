"""Self-provisioning base trees for the controller cross-tree flag-off identity tests.

The ladder tests (CTRL-71, 75/76, 79, 107 lever 1 and lever 2) prove flag OFF is the pre-feature run by
dumping the resolved run (thresholds, calibration token, ctbr, parsed args, ...) from TWO source trees and
comparing them. The base tree used to come only from an env var the caller had to set by hand; when it was
unset the test aborted. This module materializes the base on demand instead:

  * the source: `git archive <commit> src` of this repo, extracted once into
    <cache>/<full commit>/src and reused;
  * the wheel: the base tree's facade asserts its OWN controller ABI (`EXPECTED_ABI` in
    wnn/control/_accel.py, strict equality), so the installed wheel cannot serve an older tree. The
    ram_controller wheel is built from the base tree's own Rust source (`maturin build --release -m
    controller/Cargo.toml`, the repo-pinned toolchain) and unpacked into <cache>/wheels/<key>, keyed by the
    git tree hashes of controller/ + core/ + the workspace Cargo files, so bases sharing the same controller
    Rust share one build. Each build gets its own fresh cargo target dir (see _build_env). The unpacked wheel
    must report the base facade's EXPECTED_ABI before it is published to the cache, and again on every use.

The returned PYTHONPATH puts the base wheel dir first (shadowing the installed wheel) and the base src second.
An explicitly set env var still wins (e.g. a hand-made tree, or a CI box with its own cache).

Cache root: $WNN_TEST_BASE_TREES, default /Volumes/20260401-WDBlack-SN850X-2TB/wnn7/test_base_trees.
Builds run with CARGO_BUILD_JOBS (default 6) under the caller's niceness; provisioning is flock-serialized.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

DEFAULT_CACHE = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/test_base_trees"
ACCEL = "src/wnn/ram/strategies/accelerator"
WHEEL_KEY_PATHS = (f"{ACCEL}/controller", f"{ACCEL}/core", f"{ACCEL}/Cargo.toml", f"{ACCEL}/Cargo.lock")
COMPLETE = ".complete"


def base_pythonpath(env_var: str, commit: str) -> str:
	"""$env_var if set, else the provisioned <base wheel dir>:<base src> of `commit`."""
	explicit = os.environ.get(env_var)
	if explicit:
		return explicit
	return provision(commit)


def provision(commit: str) -> str:
	repo = _repo_root()
	full = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").strip()
	root = os.environ.get("WNN_TEST_BASE_TREES", DEFAULT_CACHE)
	os.makedirs(root, exist_ok=True)
	with _locked(os.path.join(root, ".lock")):
		tree = _materialize_tree(repo, full, root)
		site = _materialize_wheel(repo, full, tree, root)
	_check_abi(site, tree)
	return os.pathsep.join((site, os.path.join(tree, "src")))


def source_tree(commit: str) -> str:
	"""The extracted <cache>/<full commit>/src of `commit` alone (no wheel): for a base that runs on the SAME wheel
	as this tree (a Python-only change), whose caller puts that wheel in front."""
	repo = _repo_root()
	full = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").strip()
	root = os.environ.get("WNN_TEST_BASE_TREES", DEFAULT_CACHE)
	os.makedirs(root, exist_ok=True)
	with _locked(os.path.join(root, ".lock")):
		tree = _materialize_tree(repo, full, root)
	return os.path.join(tree, "src")


def _repo_root() -> str:
	return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(repo: str, *args: str) -> str:
	return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=True).stdout


@contextlib.contextmanager
def _locked(path: str):
	with open(path, "w") as fh:
		fcntl.flock(fh, fcntl.LOCK_EX)
		try:
			yield
		finally:
			fcntl.flock(fh, fcntl.LOCK_UN)


def _fresh_tmp(dest: str) -> str:
	tmp = dest + ".tmp"
	shutil.rmtree(tmp, ignore_errors=True)
	os.makedirs(tmp)
	return tmp


def _publish(tmp: str, dest: str) -> None:
	open(os.path.join(tmp, COMPLETE), "w").close()
	shutil.rmtree(dest, ignore_errors=True)
	os.rename(tmp, dest)


def _materialize_tree(repo: str, full: str, root: str) -> str:
	dest = os.path.join(root, full)
	if os.path.exists(os.path.join(dest, COMPLETE)):
		return dest
	tmp = _fresh_tmp(dest)
	tar = subprocess.run(["git", "-C", repo, "archive", "--format=tar", full, "src"], check=True, capture_output=True).stdout
	with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
		tf.extractall(tmp, filter="data")
	_publish(tmp, dest)
	return dest


def _wheel_key(repo: str, full: str) -> str:
	ids = [_git(repo, "rev-parse", f"{full}:{p}").strip() for p in WHEEL_KEY_PATHS]
	return hashlib.sha1(" ".join(ids).encode()).hexdigest()[:16]


def _materialize_wheel(repo: str, full: str, tree: str, root: str) -> str:
	key = _wheel_key(repo, full)
	dest = os.path.join(root, "wheels", key)
	if os.path.exists(os.path.join(dest, COMPLETE)):
		return dest
	tmp = _fresh_tmp(dest)
	with tempfile.TemporaryDirectory(dir=root) as out, tempfile.TemporaryDirectory(dir=root) as target:
		_build_wheel(repo, tree, target, out)
		wheels = [f for f in os.listdir(out) if f.endswith(".whl")]
		if len(wheels) != 1:
			raise RuntimeError(f"expected one ram_controller wheel in {out}, got {wheels}")
		with zipfile.ZipFile(os.path.join(out, wheels[0])) as zf:
			zf.extractall(tmp)
	_check_abi(tmp, tree)
	_publish(tmp, dest)
	return dest


def _pinned_toolchain(repo: str) -> str:
	with open(os.path.join(repo, "rust-toolchain.toml")) as fh:
		m = re.search(r'^channel\s*=\s*"([^"]+)"', fh.read(), re.M)
	if not m:
		raise RuntimeError("rust-toolchain.toml carries no channel pin")
	return m.group(1)


def _build_env(repo: str, target: str) -> dict:
	"""A fresh target dir per build: cargo's freshness check is mtime-based and a git-archived tree carries
	its COMMIT time, so an older base reusing a newer base's target dir is judged 'fresh' and silently gets the
	newer artifacts (measured: an ABI-62 tree came out as ABI 63 with a shared target dir)."""
	env = dict(os.environ)
	env.pop("CONDA_PREFIX", None)
	env["RUSTUP_TOOLCHAIN"] = _pinned_toolchain(repo)
	env["CARGO_TARGET_DIR"] = target
	env.setdefault("CARGO_BUILD_JOBS", "6")
	return env


def _build_wheel(repo: str, tree: str, target: str, out: str) -> None:
	manifest = os.path.join(tree, ACCEL, "controller", "Cargo.toml")
	cmd = [sys.executable, "-m", "maturin", "build", "--release", "-m", manifest, "-i", sys.executable, "-o", out]
	r = subprocess.run(cmd, env=_build_env(repo, target), capture_output=True, text=True)
	if r.returncode != 0:
		raise RuntimeError(f"base wheel build failed (rc={r.returncode}) for {tree}:\n{r.stderr[-4000:]}")


def _expected_abi(tree: str) -> int:
	with open(os.path.join(tree, "src", "wnn", "control", "_accel.py")) as fh:
		m = re.search(r"^EXPECTED_ABI\s*=\s*(\d+)", fh.read(), re.M)
	if not m:
		raise RuntimeError(f"no EXPECTED_ABI in the base facade of {tree}")
	return int(m.group(1))


def _check_abi(site: str, tree: str) -> None:
	"""The base wheel must be the one the base facade asserts, imported from the base wheel dir."""
	probe = "import ram_controller as c; print(c.ABI_VERSION); print(c.__file__)"
	r = subprocess.run([sys.executable, "-c", probe], env=dict(os.environ, PYTHONPATH=site), cwd="/tmp",
	                   check=True, capture_output=True, text=True)
	abi, path = r.stdout.split()[:2]
	want = _expected_abi(tree)
	if int(abi) != want or not os.path.abspath(path).startswith(os.path.abspath(site)):
		raise RuntimeError(f"base wheel {site}: ABI {abi} from {path}, the base facade expects {want}")


def args_passed(parser, argv: list[str]) -> list[str]:
	"""The arguments `argv` actually passes: RAW parse (before any resolve_* rewrites, e.g. CTRL-86's pwm_min
	None -> 0.0 plus the derived pwm_min_source), value != parser default. For assert_flag_off_equal."""
	raw = parser.parse_args(argv)
	return [k for k, v in sorted(vars(raw).items()) if not k.startswith("_") and repr(v) != repr(parser.get_default(k))]


def assert_flag_off_equal(old: dict, new: dict, label: str) -> None:
	"""Cross-tree flag-off identity of two dumps (base tree vs this tree, both flag off).

	Every non-private key other than `args` (thresholds, token, ctbr, kwarg, fold, ...) must be EQUAL. In `args`
	every key the two trees share must be equal and the base must have no key this tree lost; a key ONLY this tree
	has (a flag added after the base, or an attribute its resolution derives) must not be one the recipe argv
	passes (`_passed`, see args_passed): that is the flag-off contract. What an unpassed flag resolves to, and
	whether that moves the run, is proven by the other keys being equal. This replaces hand-kept lists of later
	keys, which went stale with every new flag.
	"""
	for key in old:
		if not key.startswith("_") and key != "args":
			assert old[key] == new[key], f"{label}: {key} moved between the base tree and this tree"
	oa, na = old["args"], new["args"]
	gone = sorted(set(oa) - set(na))
	assert not gone, f"{label}: parsed arguments missing from this tree: {gone}"
	moved = {k: (oa[k], na[k]) for k in oa if oa[k] != na[k]}
	assert not moved, f"{label}: parsed arguments moved (base, this): {moved}"
	passed = {k: na[k] for k in sorted(set(na) - set(oa)) if k in new["_passed"]}
	assert not passed, f"{label}: the recipe passes arguments the base tree does not have: {passed}"
