"""Memory checks without extra dependencies (psutil is used when installed).

system_memory() -> (total_bytes, available_bytes) or (None, None)
process_rss(pid, children=True) -> resident bytes of a process (and its children)
gpu_memory() -> [(used_bytes, total_bytes), ...] per GPU via nvidia-smi, [] if unavailable
"""
import ctypes
import os
import subprocess

GB = 1024 ** 3

try:
    import psutil
except ImportError:  # pragma: no cover - depends on the environment
    psutil = None


def system_memory():
    if psutil is not None:
        vm = psutil.virtual_memory()
        return vm.total, vm.available
    if os.name == 'nt':
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.ullTotalPhys, st.ullAvailPhys
        return None, None
    try:
        info = {}
        with open('/proc/meminfo') as f:
            for line in f:
                k, v = line.split(':', 1)
                info[k] = int(v.split()[0]) * 1024
        return info['MemTotal'], info.get('MemAvailable', info.get('MemFree'))
    except (OSError, KeyError, ValueError):
        return None, None


def _linux_children(pid):
    kids = []
    try:
        for d in os.listdir('/proc'):
            if not d.isdigit():
                continue
            try:
                with open(f'/proc/{d}/stat') as f:
                    if int(f.read().rsplit(')', 1)[1].split()[1]) == pid:
                        kids.append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    except OSError:
        pass
    return kids


def process_rss(pid, children=True):
    if psutil is not None:
        try:
            p = psutil.Process(pid)
            procs = [p] + (p.children(recursive=True) if children else [])
            return sum(q.memory_info().rss for q in procs if q.is_running())
        except psutil.Error:
            return 0
    if os.name == 'nt':
        class PMC(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        h = ctypes.windll.kernel32.OpenProcess(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED_INFORMATION | VM_READ
        if not h:
            return 0
        try:
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
            return c.WorkingSetSize if ok else 0
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    total, todo = 0, [pid]
    while todo:
        q = todo.pop()
        try:
            with open(f'/proc/{q}/status') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        total += int(line.split()[1]) * 1024
                        break
        except OSError:
            continue
        if children:
            todo.extend(_linux_children(q))
    return total


def gpu_memory():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20).stdout
        return [(int(u) * 1024 ** 2, int(t) * 1024 ** 2)
                for u, t in (line.split(',') for line in out.strip().splitlines() if line.strip())]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def describe():
    total, avail = system_memory()
    parts = [f'RAM {avail / GB:.1f}/{total / GB:.1f} GB free' if total else 'RAM unknown']
    for i, (u, t) in enumerate(gpu_memory()):
        parts.append(f'GPU{i} {(t - u) / GB:.1f}/{t / GB:.1f} GB free')
    return ', '.join(parts)
