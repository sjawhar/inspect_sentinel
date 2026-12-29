"""The stops sentinels made, kept in files, so that they hold after a restart."""

from __future__ import annotations

import errno
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)


class LastEntry(BaseModel):
    """The last entry of the request that a conversation was stopped at, in digests (`EndedOn`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    at: int
    """How many entries come before it."""
    before: str
    """The mark of those entries."""
    fields: str
    """A digest of the entry without its content."""
    size: int
    """How many content blocks it holds."""
    blocks: str
    """One digest of them all, in order."""


class Stop(BaseModel):
    """A run that a sentinel ended: what refuses the run's later requests, and nothing else of it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    """The form of the line, and how its key, its mark and its digests are made. A stop is found by them, so a server that makes any of them another way needs a new version. A server doesn't start on a line of a version it doesn't know."""
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    """When the run was stopped, for whoever reads the file."""
    run: str
    """The run's key."""
    status: int
    """The HTTP status that its later requests are refused with."""
    message: str
    """What their clients are told."""
    eval_id: str | None = None
    """For an eval's sample, the eval."""
    attempt: str = ""
    """For an eval's sample, the attempt at it that was stopped."""
    attempt_number: int = 0
    """That attempt's number. A later one starts afresh."""
    mark: str | None = None
    """For a run that neither an eval nor a header names, the mark of the request it was stopped at. Only what continues from that request is refused."""
    last: LastEntry | None = None
    """That request's last entry, where a client can add to it."""


class StopsFolder:
    """The folder that the sentinel servers of a machine keep their stops in.

    A server reads the files of every server before it as it starts. It writes its own stops to a new file, which it makes at its first, so no two servers write to one file, and none writes after a line that a crash cut short. No server deletes a file.
    """

    def __init__(self, folder: Path) -> None:
        """Read every stop in the folder.

        Args:
            folder: The folder, which must exist. A folder made here could hide that the one meant is missing, with the stops in it.

        Raises:
            OSError: If the folder or a file in it can't be read, or the folder can't be written to.
            ValueError: If a line isn't a stop, other than a file's last line where it was cut short.
        """
        # whatever they are named, since one renamed may hold stops too, but not
        # the folders there, such as `lost+found`
        files = [file for file in sorted(folder.iterdir()) if not file.is_dir()]
        self.stops = [stop for file in files for stop in _read(file)]
        if not os.access(folder, os.W_OK | os.X_OK):
            raise PermissionError(
                errno.EACCES, "The stops folder can't be written to", str(folder)
            )
        self._folder = folder
        self._unwritten = b""
        self._begin()

    def _begin(self) -> None:
        self._file = self._folder / f"{uuid4().hex}.jsonl"
        self._size = 0

    def keep(self, stop: Stop) -> None:
        """Write a stop, and wait until it is on disk. One that can't be written waits for `kept` to try again."""
        self._unwritten += stop.model_dump_json(exclude_none=True).encode()
        self._unwritten += b"\n"
        self.kept()

    def kept(self) -> bool:
        """Whether every stop is on disk, once those that aren't have been tried again."""
        if not self._unwritten:
            return True
        try:
            self._write()
        except OSError as ex:
            logger.error(
                "A sentinel's stop can't be written, so every model request is refused until it is: %s",
                ex,
            )
            return False
        self._size += len(self._unwritten)
        self._unwritten = b""
        return True

    def _write(self) -> None:
        # Opened for each write, since a file held open goes on taking stops after
        # it is deleted, and no server will read them. Another then follows it.
        if self._size > 0 and not self._file.exists():
            self._begin()
        first = self._size == 0
        file = os.open(self._file, os.O_WRONLY | (os.O_CREAT if first else 0), 0o600)
        try:
            # over whatever a write that failed left
            written = 0
            while written < len(self._unwritten):
                written += os.pwrite(
                    file, self._unwritten[written:], self._size + written
                )
            os.fsync(file)
        finally:
            os.close(file)
        if first:
            # the file's name is on disk only once its folder is
            folder = os.open(self._folder, os.O_RDONLY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)


def _read(file: Path) -> list[Stop]:
    *lines, rest = file.read_bytes().split(b"\n")
    stops: list[Stop] = []
    for number, line in enumerate(lines, 1):
        try:
            stops.append(Stop.model_validate_json(line))
        except ValidationError as ex:
            # without the line, which holds the name of a session
            raise ValueError(
                f"{file}: line {number} is not a stop that this server can read: {ex.errors()[0]['msg']}"
            ) from None
    if rest:
        # A line is written with its end, and its client is told of the stop only
        # once all of it is on disk. So this is one that a crash cut short, and
        # that nobody was told of.
        logger.warning(
            "%s: skipped the last line, which was cut short, as by a crash.", file
        )
    return stops
