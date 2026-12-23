"""Filesystem helpers."""
import os, shutil, stat, sys


def _make_writable_and_retry(func, path, _exc):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def rmtree_force(path):
    """Delete a directory tree, including read-only files (git objects on Windows). Raise if it still exists."""
    if not os.path.exists(path):
        return
    kw = {"onexc": _make_writable_and_retry} if sys.version_info >= (3, 12) else {"onerror": _make_writable_and_retry}
    shutil.rmtree(path, **kw)
    if os.path.exists(path):
        raise RuntimeError(f"could not remove old work directory: {path}")
