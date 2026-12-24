# SPDX-License-Identifier: Apache-2.0
"""Objective-C autorelease pool scoping for long-running Metal/MPS worker loops."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def _objc_pool_hooks() -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
    if sys.platform != "darwin":
        return None
    try:
        libobjc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        push = libobjc.objc_autoreleasePoolPush
        push.argtypes = []
        push.restype = ctypes.c_void_p
        pop = libobjc.objc_autoreleasePoolPop
        pop.argtypes = [ctypes.c_void_p]
        pop.restype = None
        return push, pop
    except (OSError, AttributeError):
        return None


@contextmanager
def autorelease_pool() -> Iterator[None]:
    """Drain Objective-C/Metal objects autoreleased during an execution step.

    PyTorch MPS operations executed inside Python worker threads that lack a
    Cocoa run loop enqueue autoreleased Metal command buffers and contexts
    onto the thread's root pool. Without an enclosing pool frame, those
    objects accumulate linearly for the lifetime of the worker process.
    """
    hooks = _objc_pool_hooks()
    if hooks is None:
        yield
        return
    push, pop = hooks
    token = push()
    try:
        yield
    finally:
        pop(token)
