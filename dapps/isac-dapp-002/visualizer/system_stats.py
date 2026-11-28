#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Live GPU and CPU load of the dApp processes, for the visualizer's system panel.

GPU: NVML through ctypes (``libnvidia-ml.so.1`` is mounted by the NVIDIA container runtime), so no
Python package is needed. NVML indexes physical GPUs and ignores ``CUDA_VISIBLE_DEVICES``. On
unified-memory parts (GB10) the device memory query is unsupported, so memory is the sum over the
GPU's compute processes against the system memory they share.

CPU: utime + stime from ``/proc/<pid>/stat`` of the processes sharing the visualizer's PID
namespace, as cores used since the previous sample.
"""
import ctypes
import os
import time
from pathlib import Path

MIN_PERIOD_S = 1.0
# /proc comm is truncated to 15 characters.
PROCESSES = {"model": ("triton_python_b",), "dapp": ("isac_srs_dapp",)}


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


class _Process(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong),
                ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint),
                ("cc_protected", ctypes.c_ulonglong)]


MAX_PROCESSES = 64
NVML_VALUE_NOT_AVAILABLE = 2**64 - 1


def _system_memory_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


class Gpu:
    def __init__(self, index: int = 0):
        self.lib = self.handle = self.processes = None
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            return
        handle = ctypes.c_void_p()
        if lib.nvmlInit_v2() == 0 and lib.nvmlDeviceGetHandleByIndex_v2(
                index, ctypes.byref(handle)) == 0:
            self.lib, self.handle = lib, handle
            self.processes = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)

    def _process_memory(self):
        if self.processes is None:
            return None
        count, procs = ctypes.c_uint(MAX_PROCESSES), (_Process * MAX_PROCESSES)()
        if self.processes(self.handle, ctypes.byref(count), procs) != 0:
            return None
        return sum(p.used for p in procs[:count.value] if p.used != NVML_VALUE_NOT_AVAILABLE)

    def read(self) -> dict:
        if self.lib is None or self.handle is None:
            return {}
        out = {}
        util, mem = _Utilization(), _Memory()
        if self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(util)) == 0:
            out["gpu_busy_pct"] = int(util.gpu)
        if self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(mem)) == 0 and mem.total:
            used, total = mem.used, mem.total
        else:
            used, total = self._process_memory(), _system_memory_bytes()
        if used is not None and total:
            out["gpu_mem_used_gb"] = round(used / 2**30, 2)
            out["gpu_mem_total_gb"] = round(total / 2**30, 1)
        return out


def cpu_ticks(stat_line: str) -> float:
    """utime + stime of one ``/proc/<pid>/stat`` line, in clock ticks."""
    fields = stat_line[stat_line.rindex(")") + 2:].split()
    return float(fields[11]) + float(fields[12])


def _comm(pid: str) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""


class SystemStats:
    def __init__(self, gpu_index: int = 0):
        self.gpu = Gpu(gpu_index)
        self.tick = os.sysconf("SC_CLK_TCK")
        self.self_pid = str(os.getpid())
        self.prev = None
        self.last = {}

    def _ticks(self) -> dict:
        totals = dict.fromkeys(list(PROCESSES) + ["visualizer"], 0.0)
        for pid in filter(str.isdigit, os.listdir("/proc")):
            name = "visualizer" if pid == self.self_pid else next(
                (k for k, comms in PROCESSES.items() if _comm(pid) in comms), None)
            if name is None:
                continue
            try:
                totals[name] += cpu_ticks(Path(f"/proc/{pid}/stat").read_text())
            except (OSError, ValueError, IndexError):
                continue
        return totals

    def sample(self) -> dict:
        now = time.monotonic()
        if self.prev and now - self.prev[0] < MIN_PERIOD_S:
            return self.last
        ticks = self._ticks()
        out = self.gpu.read()
        if self.prev:
            dt = (now - self.prev[0]) * self.tick
            for k, v in ticks.items():
                out[f"cpu_{k}_cores"] = round(max(0.0, v - self.prev[1][k]) / dt, 3)
        self.prev, self.last = (now, ticks), out
        return out
