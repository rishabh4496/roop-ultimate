"""Run the app on the Windows *segment heap* instead of the NT heap.

Why (measured 2026-12-08, RTX 4070 / i9-14900K, the user's 55,961-frame 720p clip):

* A full-length job ran Stage 2 at ~21 fps and Stage 3 at **1.5-1.9 fps** (a fresh process
  renders the same clip at ~27 fps). The process held 23 GB private / 4 GB working set.
* py-spy ``--native --gil`` on the live process: ~94% of the time the interpreter lock was
  held, the holder was inside ``RtlAllocateHeap`` / ``RtlFreeHeap``. numpy allocates and frees
  array data with the GIL held, so every allocation on a fragmented NT heap serialised all ten
  Stage 3 workers; one core busy, GPU 4-30%.
* The NT heap keeps large free blocks (above its bucketed sizes, below the VirtualAlloc
  threshold) on a linear free list. Microbench (``scripts/benchmarks/bench_heap_fragmentation.py``):
  one numpy alloc+free of face-crop sizes took 329 ns fresh, 3,246 ns with 1.2 GB of
  interleaved live blocks, 7,383 ns with 2.4 GB. The segment heap stayed at 406 / 505 / 471 ns.

The segment heap can be chosen per process only by the executable's manifest
(``<heapType>SegmentHeap</heapType>``, Windows 10 2004+) or by an admin-only IFEO registry key.
So :func:`relaunch_if_needed` keeps a manifest-patched copy of the base interpreter in the
venv's ``Scripts`` folder (``python_segheap.exe``; the venv's ``pyvenv.cfg`` one level up makes it
the venv interpreter) and re-runs the entry script under it. Everything falls back to the
plain interpreter on any failure; ``ROOP_SEGMENT_HEAP=0`` turns the relaunch off.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from typing import List, Optional, Sequence

from roop.degrade import swallowed as _swallowed

ENV_SWITCH = "ROOP_SEGMENT_HEAP"           # 0 = stay on the NT heap
ENV_CHILD = "_ROOP_SEGMENT_HEAP_CHILD"     # the relaunching PARENT's pid, set for the child it starts
EXE_NAME = "python_segheap.exe"
BUILD_VERSION = 2                          # bump to force a rebuild of existing copies

_NT_HEAP_SIGNATURE = 0xFFEEFFEE            # _HEAP.SegmentSignature, offset 0x10
_SEGMENT_HEAP_SIGNATURE = 0xDDEEDDEE       # _SEGMENT_HEAP.Signature, offset 0x10
_HEAP_TYPE_XML = ('<ws2:heapType xmlns:ws2="http://schemas.microsoft.com/SMI/2020/WindowsSettings">'
                  'SegmentHeap</ws2:heapType>')

_DLL_HANDLES: list = []


def _log(msg: str) -> None:
    print(f"[SegmentHeap] {msg}", flush=True)


# ── what heap is this process on ─────────────────────────────────────────────────────────────
def process_heap_kind() -> str:
    """``"segment"``, ``"nt"``, ``"unknown"``, or ``"n/a"`` off Windows."""
    if sys.platform != "win32":
        return "n/a"
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetProcessHeap.restype = ctypes.c_void_p
        heap = k32.GetProcessHeap()
        sig = ctypes.c_uint32.from_address(heap + 0x10).value
    except Exception as exc:
        _swallowed("roop/segment_heap.py:process_heap_kind", exc, "heap kind reported as unknown")
        return "unknown"
    return {_NT_HEAP_SIGNATURE: "nt", _SEGMENT_HEAP_SIGNATURE: "segment"}.get(sig, "unknown")


# ── manifest ─────────────────────────────────────────────────────────────────────────────────
def manifest_with_segment_heap(xml: str) -> str:
    """Return *xml* with a ``heapType=SegmentHeap`` windows setting. Idempotent."""
    if "heapType" in xml:
        return xml
    m = re.search(r"<windowsSettings[^>]*>", xml)
    if m:
        return xml[:m.end()] + "\n      " + _HEAP_TYPE_XML + xml[m.end():]
    block = ('\n  <application xmlns="urn:schemas-microsoft-com:asm.v3">\n    <windowsSettings>\n      '
             + _HEAP_TYPE_XML + '\n    </windowsSettings>\n  </application>\n')
    i = xml.rfind("</assembly>")
    if i < 0:
        raise ValueError("not an assembly manifest")
    return xml[:i] + block + xml[i:]


def _kernel32():
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.LoadLibraryExW.restype = wintypes.HMODULE
    k32.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
    k32.FreeLibrary.argtypes = [wintypes.HMODULE]
    k32.FindResourceW.restype = ctypes.c_void_p
    k32.FindResourceW.argtypes = [wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p]
    k32.LoadResource.restype = ctypes.c_void_p
    k32.LoadResource.argtypes = [wintypes.HMODULE, ctypes.c_void_p]
    k32.LockResource.restype = ctypes.c_void_p
    k32.LockResource.argtypes = [ctypes.c_void_p]
    k32.SizeofResource.restype = wintypes.DWORD
    k32.SizeofResource.argtypes = [wintypes.HMODULE, ctypes.c_void_p]
    k32.BeginUpdateResourceW.restype = wintypes.HANDLE
    k32.BeginUpdateResourceW.argtypes = [wintypes.LPCWSTR, wintypes.BOOL]
    k32.UpdateResourceW.restype = wintypes.BOOL
    k32.UpdateResourceW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, wintypes.WORD,
                                    ctypes.c_void_p, wintypes.DWORD]
    k32.EndUpdateResourceW.restype = wintypes.BOOL
    k32.EndUpdateResourceW.argtypes = [wintypes.HANDLE, wintypes.BOOL]
    return k32


_RT_MANIFEST = 24
_MANIFEST_ID = 1


def read_manifest(exe: str) -> str:
    import ctypes
    k32 = _kernel32()
    h = k32.LoadLibraryExW(exe, None, 0x2)          # LOAD_LIBRARY_AS_DATAFILE
    if not h:
        raise OSError(f"LoadLibraryEx({exe}) failed: {ctypes.get_last_error()}")
    try:
        r = k32.FindResourceW(h, ctypes.c_void_p(_MANIFEST_ID), ctypes.c_void_p(_RT_MANIFEST))
        if not r:
            raise OSError("no manifest resource")
        size = k32.SizeofResource(h, r)
        return ctypes.string_at(k32.LockResource(k32.LoadResource(h, r)), size).decode("utf-8")
    finally:
        k32.FreeLibrary(h)


def write_manifest(exe: str, xml: str) -> None:
    import ctypes
    k32 = _kernel32()
    raw = xml.encode("utf-8")
    hu = k32.BeginUpdateResourceW(exe, False)
    if not hu:
        raise OSError(f"BeginUpdateResource failed: {ctypes.get_last_error()}")
    buf = ctypes.create_string_buffer(raw, len(raw))
    if not k32.UpdateResourceW(hu, ctypes.c_void_p(_RT_MANIFEST), ctypes.c_void_p(_MANIFEST_ID), 0,
                               buf, len(raw)):
        err = ctypes.get_last_error()
        k32.EndUpdateResourceW(hu, True)
        raise OSError(f"UpdateResource failed: {err}")
    if not k32.EndUpdateResourceW(hu, False):
        raise OSError(f"EndUpdateResource failed: {ctypes.get_last_error()}")


# ── the interpreter copy ─────────────────────────────────────────────────────────────────────
def _base_executable() -> str:
    return getattr(sys, "_base_executable", None) or sys.executable


def _runtime_dlls(base_dir: str) -> List[str]:
    """DLLs python.exe loads from its own folder: python3XX.dll and what that needs (conda's links zlib.dll)."""
    want = {f"python{sys.version_info[0]}{sys.version_info[1]}.dll", "python3.dll",
            "vcruntime140.dll", "vcruntime140_1.dll", "zlib.dll"}
    return sorted(n for n in os.listdir(base_dir) if n.lower() in want)


def _stamp_text(base_exe: str) -> str:
    st = os.stat(base_exe)
    return f"v{BUILD_VERSION}|{os.path.normcase(base_exe)}|{st.st_size}|{int(st.st_mtime)}|ok"


def _failed(stamp_text: str) -> str:
    return stamp_text[:-len("|ok")] + "|failed"


def target_dir() -> Optional[str]:
    """``<venv>/Scripts``: only a venv has the ``pyvenv.cfg`` that makes a copy there the venv's
    interpreter. ``None`` outside a venv (the copy would not see the app's packages)."""
    if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        return None
    if not os.path.isfile(os.path.join(sys.prefix, "pyvenv.cfg")):
        return None
    return os.path.join(sys.prefix, "Scripts")


def _probe(exe: str, app_dir: str) -> bool:
    """Start the copy once: it must come up on the segment heap with numpy and cv2 importable."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from roop import segment_heap as s; "
            "s.prepare_child(); import ctypes, numpy, cv2; print('HEAP=' + s.process_heap_kind())")
    env = dict(os.environ)                 # same environment the relaunch will use
    env[ENV_CHILD] = str(os.getpid())
    try:
        out = subprocess.run([exe, "-c", code, app_dir], env=env, capture_output=True, text=True,
                             timeout=120)
    except Exception as exc:
        _swallowed("roop/segment_heap.py:probe", exc, f"[SegmentHeap] probe could not start {exe}")
        return False
    if "HEAP=segment" in out.stdout:
        return True
    _log(f"probe failed (exit {out.returncode}): {(out.stdout + out.stderr).strip()[-400:]}")
    return False


def ensure_interpreter(app_dir: str) -> Optional[str]:
    """Path of a working segment-heap interpreter for this venv, building it if needed."""
    dest_dir = target_dir()
    if dest_dir is None:
        return None
    base_exe = _base_executable()
    exe = os.path.join(dest_dir, EXE_NAME)
    stamp = exe + ".stamp"
    want = _stamp_text(base_exe)
    try:
        with open(stamp, "r", encoding="utf-8") as fh:
            have = fh.read().strip()
        if have == want and os.path.isfile(exe):
            return exe
        if have == _failed(want):
            return None                    # failed for this base interpreter; delete the stamp to retry
    except OSError:
        pass

    _log(f"building {exe} from {base_exe}")
    base_dir = os.path.dirname(base_exe)
    tmp = exe + ".tmp.exe"
    try:
        shutil.copy2(base_exe, tmp)
        write_manifest(tmp, manifest_with_segment_heap(read_manifest(base_exe)))
        os.replace(tmp, exe)
        for name in _runtime_dlls(base_dir):
            dst = os.path.join(dest_dir, name)
            src = os.path.join(base_dir, name)
            if not (os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                shutil.copy2(src, dst)
    except Exception as exc:
        _swallowed("roop/segment_heap.py:build", exc,
                   "[SegmentHeap] could not build the segment-heap interpreter; staying on the NT heap")
        try:
            os.remove(tmp)
        except OSError:
            pass
        return None
    ok = _probe(exe, app_dir)
    try:
        with open(stamp, "w", encoding="utf-8") as fh:
            fh.write(want if ok else _failed(want))
    except OSError:
        pass
    return exe if ok else None


# ── child side ───────────────────────────────────────────────────────────────────────────────
def is_relaunched_child() -> bool:
    """True only in the process :func:`relaunch_if_needed` started.

    The marker holds the relauncher's pid and is compared with OUR parent: every process the app
    spawns inherits the environment, and a plain ``"1"`` made a render child of the app (a
    ``distributed_render`` chunk) believe it had already been relaunched - it then stayed on the
    NT heap whenever ``sys.executable`` was the venv's ordinary ``python.exe``.
    """
    return os.environ.get(ENV_CHILD) == str(os.getppid())


def prepare_child() -> None:
    """Make conda's ``Library\\bin`` loadable; harmless in any interpreter of this install.

    conda's python.exe finds the DLLs its extension modules need (ffi-8.dll for ``_ctypes``,
    OpenSSL, sqlite, ...) relative to its OWN folder. The copy lives in the venv's Scripts, so
    that folder is registered here, before anything imports ``ctypes``/``ssl``. It runs in every
    process (the plain interpreter already finds the same folder), so no marker has to be trusted.
    """
    if sys.platform != "win32":
        return
    base = getattr(sys, "base_prefix", sys.prefix)
    dirs = [d for d in (os.path.join(base, "Library", "bin"), base) if os.path.isdir(d)]
    for d in dirs:
        try:
            _DLL_HANDLES.append(os.add_dll_directory(d))
        except OSError:
            pass
    path = os.environ.get("PATH", "")
    have = {os.path.normcase(p) for p in path.split(os.pathsep) if p}
    extra = [d for d in dirs if os.path.normcase(d) not in have]
    if extra:
        os.environ["PATH"] = os.pathsep.join([path] + extra) if path else os.pathsep.join(extra)
    if is_relaunched_child():
        _log(f"process heap: {process_heap_kind()} (pid {os.getpid()})")


# ── parent side ──────────────────────────────────────────────────────────────────────────────
def _kill_on_close_job(proc: subprocess.Popen) -> object:
    """Put *proc* in a job that dies with this process, so a killed parent never orphans it."""
    import ctypes
    from ctypes import wintypes

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _BasicLimit(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                    ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _ExtendedLimit(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BasicLimit),
                    ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(f"CreateJobObject failed: {ctypes.get_last_error()}")
    info = _ExtendedLimit()
    info.BasicLimitInformation.LimitFlags = 0x2000       # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(f"SetInformationJobObject failed: {ctypes.get_last_error()}")
    if not k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
        raise OSError(f"AssignProcessToJobObject failed: {ctypes.get_last_error()}")
    return job                                           # the handle must stay open while we wait


def relaunch_if_needed(app_dir: str, argv: Optional[Sequence[str]] = None) -> Optional[int]:
    """Re-run this script under the segment-heap interpreter and return its exit code.

    ``None`` means "carry on in this process": not Windows, switched off, already the child,
    already on the segment heap, or the copy could not be built/started.
    """
    if sys.platform != "win32" or is_relaunched_child():
        return None
    from roop.env import env_bool
    if not env_bool(ENV_SWITCH, True):
        return None
    if process_heap_kind() == "segment":
        return None
    exe = ensure_interpreter(app_dir)
    if exe is None:
        return None
    args = list(argv if argv is not None else getattr(sys, "orig_argv", [sys.executable] + sys.argv))
    cmd = [exe] + args[1:]
    env = dict(os.environ)
    env[ENV_CHILD] = str(os.getpid())
    import signal
    try:
        proc = subprocess.Popen(cmd, env=env)
    except Exception as exc:
        _swallowed("roop/segment_heap.py:relaunch", exc, f"[SegmentHeap] could not start {exe}; staying on the NT heap")
        return None
    try:
        job = _kill_on_close_job(proc)
    except Exception as exc:
        job = None
        _swallowed("roop/segment_heap.py:job", exc,
                   "[SegmentHeap] child not tied to this process (it may outlive a killed parent)")
    _log(f"running on the segment heap (pid {proc.pid})")
    # Ctrl+C / Ctrl+Break reach the child through the shared console; this process only waits.
    for sig in (signal.SIGINT, getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except (ValueError, OSError):
                pass
    rc = proc.wait()
    del job
    return rc
