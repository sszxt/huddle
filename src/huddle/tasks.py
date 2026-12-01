"""Background tasks that cannot fail in silence.

Huddle runs its long-lived loops (the supervisor, lease renewal and expiry,
membership polling, the boot-time resume) as asyncio tasks nobody awaits until
shutdown. An exception in one of those ends the task, and asyncio only says so
when the task is garbage-collected, if at all: the node keeps answering while,
say, its view of the cluster has quietly stopped updating. ``spawn`` logs the
failure the moment it happens.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

log = logging.getLogger("huddle")


def log_failure(task: asyncio.Task[Any]) -> None:
    """Done-callback: log a task that ended with an exception."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        log.error("background task %r stopped: %s", task.get_name(), exc, exc_info=exc)


def spawn[T](coro: Coroutine[Any, Any, T], *, name: str) -> asyncio.Task[T]:
    """``asyncio.create_task``, with any failure logged when it happens."""
    task = asyncio.create_task(coro, name=name)
    task.add_done_callback(log_failure)
    return task


__all__ = ["log_failure", "spawn"]
