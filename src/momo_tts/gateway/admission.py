"""Pin one immutable worker release until the client consumes the stream."""

from __future__ import annotations

import asyncio
import fcntl
from contextlib import ExitStack, contextmanager
from pathlib import Path

from fastapi import HTTPException

from ..contracts.protocol import ENGINES

SLOTS = ENGINES["index"].slots


def active_slot(directory: Path, slots=SLOTS) -> str | None:
    try:
        slot = (directory / "active").read_text().strip()
    except FileNotFoundError:
        return None
    return slot if slot in slots else None


@contextmanager
def admission(directory: Path):
    # Deployments created before the idle guard may have no maintenance file.
    with (directory / "maintenance.lock").open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise HTTPException(503, "Engine under maintenance") from None
        yield


@contextmanager
def lease_active_slot(directory: Path, slots=SLOTS):
    while slot := active_slot(directory, slots):
        with (directory / f"{slot}.lock").open("rb") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                if slot != active_slot(directory, slots):
                    continue
                raise HTTPException(503, "Active inference worker is busy") from None
            if slot == active_slot(directory, slots):
                yield slot
                return
    raise HTTPException(503, "No active inference worker")


async def pin(stack: ExitStack, state, endpoint) -> str:
    stack.enter_context(admission(state.directory))
    for attempt in range(100):
        try:
            slot = stack.enter_context(lease_active_slot(state.directory, endpoint.slots))
            break
        except HTTPException as error:
            if error.detail != "Active inference worker is busy" or attempt == 99:
                raise
            await asyncio.sleep(0.1)
    if state.residency:
        await state.residency.ensure(slot)
    return slot
