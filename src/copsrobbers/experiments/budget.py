"""Bounded spawned workers with a writer-owned timeout and RAM supervisor."""

import multiprocessing as mp
import signal
import time
from dataclasses import dataclass
from multiprocessing.connection import wait

import psutil

MIB = 1024 ** 2


class Limit(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Job:
    key: str
    kind: str
    graph_id: str | None
    params_hash: str
    payload: dict
    graph: object
    timeout_s: float
    memory_limit: int
    memory_estimate: int
    rejection: tuple | None = None


def worker_channel(channel):
    from copsrobbers.experiments.work import execute

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    process = psutil.Process()
    while True:
        try:
            job = channel.recv()
        except (EOFError, OSError):
            return
        if job is None:
            return
        started = time.perf_counter()
        cpu = time.process_time()
        peak = None
        last_sample = -1.0

        def check(sample=False):
            nonlocal peak, last_sample
            now = time.perf_counter()
            if now - started >= job.timeout_s:
                raise Limit("timeout", f"Task exceeded {job.timeout_s:g} s")
            if sample or now - last_sample >= 0.02:
                last_sample = now
                try:
                    rss = process.memory_info().rss
                except psutil.Error:
                    return
                peak = max(peak or 0, rss)
                if rss > job.memory_limit:
                    raise Limit("memory_limit", f"Worker RSS exceeded {job.memory_limit} bytes")

        status, rows, error_type, error = "completed", {}, None, None
        try:
            check(True)
            rows = execute(job, check)
            check(True)
        except Limit as exc:
            status, error_type, error = exc.status, type(exc).__name__, str(exc)
        except MemoryError as exc:
            status, error_type, error = "memory_limit", type(exc).__name__, str(exc) or "Allocation failed"
        except Exception as exc:
            status, error_type, error = "error", type(exc).__name__, str(exc)
        channel.send(dict(status=status, rows=rows if status == "completed" else {},
                          wall_s=time.perf_counter() - started, cpu_s=time.process_time() - cpu,
                          peak_rss_bytes=peak, error_type=error_type, error_message=error))


class Slot:
    def __init__(self, context):
        self.channel, child = context.Pipe()
        self.worker = context.Process(target=worker_channel, args=(child,), daemon=True)
        self.worker.start()
        child.close()
        self.process = psutil.Process(self.worker.pid)
        self.job = None
        self.started = self.peak = None

    def close(self):
        if self.worker.is_alive():
            self.worker.terminate()
        self.worker.join(timeout=0.5)
        if self.worker.is_alive():
            self.worker.kill()
            self.worker.join()
        self.channel.close()
        self.worker.close()


class Pool:
    def __init__(self, resources):
        self.context = mp.get_context("spawn")
        self.max_workers = resources["workers"]
        self.deadline = time.perf_counter() + resources["max_total_wall_s"]
        # Reserve half the current host headroom for the OS and other work.
        self.memory = min(resources["total_memory_limit_bytes"], psutil.virtual_memory().available // 2)
        self.slots = []

    def close(self):
        for slot in self.slots:
            slot.close()
        self.slots.clear()

    @property
    def expired(self):
        return time.perf_counter() >= self.deadline

    def _memory_snapshot(self):
        resident = 0
        for slot in self.slots:
            try:
                rss = slot.process.memory_info().rss
            except psutil.Error:
                continue
            resident += rss
            if slot.job is not None:
                slot.peak = max(slot.peak or 0, rss)
        return resident

    def batch(self, jobs, begin, finish):
        pending = iter(jobs)
        job = next(pending, None)
        while job is not None or any(slot.job is not None for slot in self.slots):
            self._memory_snapshot()
            while job is not None:
                if self.expired:
                    finish(job, failure("skipped_budget", "Total wall-clock budget exhausted"))
                elif job.rejection is not None:
                    finish(job, failure(*job.rejection))
                elif job.memory_estimate > job.memory_limit:
                    finish(job, failure("memory_limit", "Estimated memory exceeds the task limit"))
                elif job.memory_estimate > self.memory:
                    finish(job, failure("skipped_budget", "Estimated memory exceeds the available worker budget"))
                elif not self._submit(job, begin):
                    break
                job = next(pending, None)
            active = {slot.channel: slot for slot in self.slots if slot.job is not None}
            if not active:
                continue
            for channel in wait(active, timeout=0.015):
                slot = active[channel]
                try:
                    outcome = channel.recv()
                except (EOFError, OSError):
                    self._stop(slot, finish, "error", "Worker exited before sending a result")
                    continue
                elapsed = time.perf_counter() - slot.started
                if (outcome["wall_s"] > slot.job.timeout_s or elapsed > slot.job.timeout_s + 0.25
                        or self.expired):
                    self._stop(slot, finish, "interrupted" if self.expired else "timeout",
                               "Worker exceeded the parent deadline")
                    continue
                peaks = [value for value in (slot.peak, outcome["peak_rss_bytes"]) if value is not None]
                outcome["peak_rss_bytes"] = max(peaks, default=None)
                if peaks and max(peaks) > slot.job.memory_limit:
                    self._stop(slot, finish, "memory_limit", "Measured worker RSS exceeded task limit")
                    continue
                finish(slot.job, outcome)
                slot.job = None
                if outcome["status"] == "memory_limit":
                    self.slots.remove(slot)
                    slot.close()
            for slot in list(self.slots):
                if slot.job is None:
                    continue
                elapsed = time.perf_counter() - slot.started
                if self.expired:
                    self._stop(slot, finish, "interrupted", "Total wall-clock budget exhausted")
                elif elapsed > slot.job.timeout_s:
                    self._stop(slot, finish, "timeout", f"Task exceeded {slot.job.timeout_s:g} s")
                elif slot.peak and slot.peak > slot.job.memory_limit:
                    self._stop(slot, finish, "memory_limit", "Measured worker RSS exceeded task limit")
            if self._memory_snapshot() > self.memory:
                active_slots = [slot for slot in self.slots if slot.job is not None]
                if active_slots:
                    largest = max(active_slots, key=lambda slot: slot.peak or 0)
                    self._stop(largest, finish, "memory_limit", "Combined worker RSS exceeded the run limit")

    def _submit(self, job, begin):
        active = [slot for slot in self.slots if slot.job is not None]
        reserved = sum(max(slot.peak or 0, slot.job.memory_estimate) for slot in active)
        if reserved + job.memory_estimate > self.memory or len(active) >= self.max_workers:
            return False
        idle = [slot for slot in self.slots if slot.job is None]
        slot = idle[0] if idle else Slot(self.context)
        if not idle:
            self.slots.append(slot)
        if self._memory_snapshot() + job.memory_estimate > self.memory:
            for unused in idle[1:]:
                self.slots.remove(unused)
                unused.close()
        begin(job)
        slot.job, slot.started, slot.peak = job, time.perf_counter(), None
        slot.cpu_before = _cpu(slot.process)
        try:
            slot.channel.send(job)
        except (BrokenPipeError, OSError):
            self.slots.remove(slot)
            slot.close()
            raise RuntimeError("Could not send job to worker")
        return True

    def _stop(self, slot, finish, status, message):
        outcome = failure(status, message)
        outcome.update(wall_s=time.perf_counter() - slot.started, peak_rss_bytes=slot.peak)
        current = _cpu(slot.process)
        if current is not None and slot.cpu_before is not None:
            outcome["cpu_s"] = max(0.0, current - slot.cpu_before)
        self.slots.remove(slot)
        slot.close()
        finish(slot.job, outcome)


def failure(status, message):
    return dict(status=status, rows={}, wall_s=None, cpu_s=None, peak_rss_bytes=None,
                error_type="BudgetLimit" if status != "error" else "WorkerError", error_message=message)


def _cpu(process):
    try:
        times = process.cpu_times()
        return times.user + times.system
    except psutil.Error:
        return None
