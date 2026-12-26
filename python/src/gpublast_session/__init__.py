"""Synchronous client for the local gpublast session protocol."""

import json
import os
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal, TypedDict

PathLike = str | os.PathLike[str]


class RequestError(RuntimeError):
    """The server rejected a request. The session remains usable."""


class SessionError(RuntimeError):
    """The process failed or the session is no longer usable."""


@dataclass(frozen=True)
class Hit:
    query_id: str
    subject_id: str
    pident: float
    length: int
    mismatch: int
    gapopen: int
    qstart: int
    qend: int
    sstart: int
    send: int
    strand: Literal["+", "-"]
    score: int
    qcov: float
    cigar: str


class SearchStats(TypedDict):
    query_count: int
    total_hits: int
    emitted_hits: int
    truncated: bool
    seed_count: int
    threads: int


class PrimerStats(TypedDict):
    label: str
    sites: int
    products: int
    primers_over_site_cap: int
    scan_backend: str


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[Hit, ...]
    stats: SearchStats
    tsv: str


@dataclass(frozen=True)
class PrimerResult:
    products: str
    summary: str
    sites: str
    stats: PrimerStats


class Session:
    """One persistent child process. Use as a context manager."""

    def __init__(
        self,
        db: PathLike,
        *,
        binary: PathLike = "gpublast",
        backend: Literal["cpu", "cuda", "auto"] = "cpu",
        threads: int = 0,
        device: int = 0,
        scan_tile: int | None = None,
        vram_mib: int | None = None,
    ):
        cmd = [
            os.fspath(binary),
            "session",
            "--db",
            str(Path(db).absolute()),
            "--backend",
            backend,
            "--threads",
            str(threads),
            "--device",
            str(device),
        ]
        for flag, value in (("--scan-tile", scan_tile), ("--vram-mib", vram_mib)):
            if value is not None:
                cmd.extend((flag, str(value)))
        self._lock = threading.RLock()
        self._err = tempfile.TemporaryFile()  # noqa: SIM115 - owned until close()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._err,
                encoding="utf-8",
            )
        except OSError as exc:
            self._err.close()
            raise SessionError(f"cannot launch {cmd[0]}: {exc}") from exc

    @property
    def pid(self) -> int:
        return self._proc.pid

    def __enter__(self) -> "Session":  # noqa: PYI034 - support Python 3.10
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._err.closed:
                return
            proc = self._proc
            assert proc.stdin and proc.stdout
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            proc.stdout.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self._err.close()

    def _request(
        self,
        op: str,
        path: PathLike | None,
        args: Sequence[str],
        cancel_file: PathLike | None,
    ) -> dict:
        if (
            not isinstance(args, Sequence)
            or isinstance(args, str)
            or not all(isinstance(v, str) for v in args)
        ):
            raise TypeError("args must be a sequence of separate CLI tokens")
        message: dict[str, object] = {"op": op, "args": list(args)}
        if path is not None:
            message["path"] = str(Path(path).absolute())
        if cancel_file is not None:
            message["cancel_file"] = str(Path(cancel_file).absolute())
        payload = json.dumps(message)
        with self._lock:
            proc = self._proc
            if self._err.closed:
                raise SessionError("session closed")
            assert proc.stdin and proc.stdout
            try:
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise EOFError("session ended before replying")
                reply = json.loads(line)
                if reply.get("schema_version") != 1:
                    raise ValueError("expected gpublast session schema 1")
                if reply["ok"] is False:
                    raise RequestError(str(reply["error"]))
                if reply["ok"] is not True or not isinstance(reply["result"], dict):
                    raise ValueError("invalid response envelope")
                return reply["result"]
            except (EOFError, OSError, ValueError, KeyError, TypeError) as exc:
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                self._err.seek(max(0, self._err.seek(0, 2) - 4096))
                detail = self._err.read().decode("utf-8", "replace").strip()
                self.close()
                raise SessionError(f"{op}: {exc}. {detail}") from exc
            except (KeyboardInterrupt, SystemExit):
                self.close()
                raise

    def release_device(self) -> None:
        """Free cached device data while retaining the open database."""
        self._request("release", None, (), None)

    def search(
        self,
        path: PathLike,
        *,
        args: Sequence[str] = (),
        cancel_file: PathLike | None = None,
    ) -> SearchResult:
        result = self._request("search", path, args, cancel_file)
        try:
            names = [f.name for f in fields(Hit)]
            hits = tuple(
                Hit(**{key: row[key] for key in names}) for row in result["hits"]
            )
            return SearchResult(hits, result["stats"], result["tsv"])
        except (KeyError, TypeError) as exc:
            self.close()
            raise SessionError(f"incompatible search schema: {exc}") from exc

    def primer(
        self,
        path: PathLike,
        *,
        args: Sequence[str] = (),
        cancel_file: PathLike | None = None,
    ) -> PrimerResult:
        result = self._request("primer", path, args, cancel_file)
        try:
            return PrimerResult(
                result["products"], result["summary"], result["sites"], result["stats"]
            )
        except (KeyError, TypeError) as exc:
            self.close()
            raise SessionError(f"incompatible primer schema: {exc}") from exc
