"""Opt-in R4 timings. Emit only fixed stage names and aggregate metrics."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import sys
from time import perf_counter, strftime, time

stage_sink = ContextVar("r4_stage_sink", default=None)

@contextmanager
def stage(name: str, *, cuda: bool = False):
    diagnostics = os.environ.get("ESUR_R4_DIAGNOSTICS") == "1"
    worker_events = os.environ.get("ESUR_R4_STAGE_EVENTS") == "1"
    sink = stage_sink.get()
    if not (diagnostics or worker_events or sink):
        yield
        return

    def emit(state, **metrics):
        fields = dict(stage=name, state=state, pid=os.getpid(), unix_time=time(),
                      local_time=strftime("%H:%M:%S"), **metrics)
        if diagnostics or worker_events:
            print("ESUR_R4_STAGE " + json.dumps(fields), file=sys.stderr, flush=True)
        if sink:
            sink(fields)

    emit("started")
    started = perf_counter()
    torch = sys.modules.get("torch") if diagnostics and cuda else None
    try:
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        yield
        metrics = {}
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            metrics = dict(
                cuda_free_bytes=free, cuda_total_bytes=total,
                torch_allocated_bytes=torch.cuda.memory_allocated(),
                torch_reserved_bytes=torch.cuda.memory_reserved(),
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
        emit("finished", seconds=perf_counter() - started, **metrics)
    except BaseException as exc:
        emit("failed", seconds=perf_counter() - started, error_type=type(exc).__name__)
        raise
