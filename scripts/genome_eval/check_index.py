"""Verify indexed megablast opens a database index on Linux, outside timing."""

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path


def check(root):
    jobs = json.loads((root / "report.json").read_text())["searches"]
    libc = ctypes.CDLL(None, use_errno=True)
    indexes = list(root.glob("nucl.*.idx"))
    if not indexes:
        raise RuntimeError("no index volumes")
    for name, expected in [("megablast", False), ("megablast_indexed", True)]:
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        try:
            for path in indexes:
                if libc.inotify_add_watch(fd, os.fsencode(path), 0x20) < 0:  # IN_OPEN
                    raise OSError(ctypes.get_errno(), str(path))
            subprocess.run(
                jobs[name]["argv"], cwd=root, stdout=subprocess.DEVNULL, check=True
            )
            try:
                observed = bool(os.read(fd, 65536))
            except BlockingIOError:
                observed = False
            print(name, "opened .idx:", observed)
            if observed != expected:
                raise RuntimeError("unexpected index activity")
        finally:
            os.close(fd)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
