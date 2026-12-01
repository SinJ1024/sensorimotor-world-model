"""DAIC-only start-up hook (put on PYTHONPATH by the baseline job scripts).

The umbrella project share (NFSv4 ACL) refuses chmod. Lightning saves a checkpoint to a temp file in
TMPDIR (node-local /tmp) and moves it into the run directory; across file systems shutil.move falls
back to copy2, which copies the data and then calls copystat -> chmod -> PermissionError, killing the
run although the file is complete. Ignore exactly that error in shutil.copystat.
"""
import shutil

_copystat = shutil.copystat


def _copystat_tolerant(src, dst, *, follow_symlinks=True):
    try:
        _copystat(src, dst, follow_symlinks=follow_symlinks)
    except PermissionError:
        pass


shutil.copystat = _copystat_tolerant
