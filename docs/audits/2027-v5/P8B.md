# P8B — One memory gate, frame leases and a resource planner that leaves the look alone

**Status: `PASS_WITH_LIMITS`** (branch `v5-p8b-admission`, 2026-12-23). `P8B.json` is the 2026-12-21 receipt of the earlier pass and is unchanged; this page describes the code now.

## What was wrong

| Finding | Severity | Fix |
|---|---|---|
| The limit on frames in flight was computed and printed, but the threaded route and the stabiliser's block route never read it; `byte_budget.py` had no user | high | every route takes a lease before it decodes |
| Full work queues counted as memory pressure. A GPU-bound render keeps them full, so healthy renders reported throttling and a lowered swap batch never recovered | high | only memory counts |
| The stabiliser's block size comes from free RAM and changes the picture; a resumed render could switch size, or route, halfway through a video | high | the finished parts' size is recorded and reused |
| With little VRAM the governor lowered GPEN 2048 or 1024 to as little as 512 | high | the chosen size stays; the terminal says memory is short |
| A reader thread that raised left the workers waiting for good, with no message | high | the render ends and reports the error |
| Frames admitted since the last memory reading were not subtracted from it | medium | counted until the next reading |
| Step down and recovery used the same threshold | low | recovery needs 2% of the total more |

## How admission works

`UnifiedRuntimeScheduler` owns one ledger (`byte_budget.DeviceBudget`) per render. All sizes are bytes.

- **Lease:** one per frame on the threaded and stream routes, one per block of frames on the stabilised route. It names
  job, frame, owner, device, bytes, backing buffer and the event that returns it. It is taken before decoding and
  returned after the frame is written. A second return is refused; a stopped or failed render drains the rest.
- **Rule:** a lease is granted when it fits both the route's cap and free host memory minus a reserve (512 MiB, or 2.5%
  of RAM if larger). Free memory is the smaller of free RAM and what Windows still lets the process commit.
- **Shortage:** acts on the next frame. One lease is always allowed, so a render slows down and cannot stop itself.
- **Tuning:** separate and slower: two low readings step down, four clear ones step up. It never goes under the frames
  the workers need.
- **Unknown sensor:** no RAM reading means the workers' minimum and no more. No VRAM reading on a PC with a GPU does not
  undo a VRAM step down.
- **Shown:** each decision (measured, unknown, thresholds crossed, leases out, suggested limit, limit to return to) is in
  the pipeline status under `governor.admission`.
- **Never changed by memory:** model, enhancer size, precision, and the block size of a render that has finished parts.

| Module | Role |
|---|---|
| `runtime_scheduler.py`, `byte_budget.py` | production: the one admission owner for frames |
| `vram_governor.py`, `session_pool.py`, `gpu_recovery.py` | production: swap batch and model contexts, before and during a render |
| `procmgr_stabilization.py` | production: block size and width |
| `unified_runtime_scheduler.py`, `vram_ram_manager.py` | no production caller; kept for their tests |
| `hardware_streamer.py`, `pipeline_concurrency.py` | not used by a render |

## Checks

| Check | Result |
|---|---|
| Packet's memory, scheduler, streamer and recovery tests, with the new ones | 198 passed, 0 failed |
| New tests for leases, pressure, both routes, resume and GPEN | 31 passed; all 30 written first failed on the old code |
| Full non-GPU backend suite, 29 parallel parts | 10,286 passed, 37 failed; none left, see below |
| Independent review (one Haiku agent, not the author) | no deadlock found; 2 of 8 findings fixed, 6 answered below |

**The 37 suite failures.** Three were a test that searched the source for the exact line this stage changed; it now names
the new line. The other 34, in seven files, need the shared update or render lock, or met a Windows temporary-folder
error, while other test processes ran beside them. Those files pass when run apart (277 passed).

**RTX 4070, real render.** 1280x720, two real people, 8 workers, 600 frames per run, gate off / on / on / off. The PC had
about 1 GB of its 31.7 GB of RAM free, so the gate was working under real pressure.

| Route | Gate off | Gate on | Difference between outputs |
|---|---|---|---|
| Stabilised blocks | 52.3 s, 51.7 s | 50.9 s, 54.4 s | at most 0.277 of 255 (off against off: 0.260) |
| Threaded | 46.7 s, 48.6 s | 47.0 s, 43.9 s | none |

- The speed difference is within run-to-run noise. Every lease was returned.
- With the free-RAM reading forced to 0.3 GB, each route held one lease at a time and gave the same 150 pictures as the
  normal run. The threaded route then took 36.4 s instead of 11.9 s; the block route took 13.0 s against 12.7 s.
- On the threaded route the swap model ran on CUDA: its TensorRT engine for batch 8 took 227 s to build and then missed
  its time limit. That happened with the gate off.

**Review findings not changed.** Two need a missing fallback frame, which no code path produces. One is a harmless extra
decoded frame after a stop. One asked whether an error in flight can be hidden; Python reports it at that point. One is
that a recorded block may be larger than today's free RAM: the gate then holds one block at a time, because a smaller
block would change the picture. The last is the first limit below.

## Limits

- `UNVERIFIED`: RTX 3060 Laptop, shared-memory GPUs, several GPUs, long renders, and a real out-of-memory event.
- A render started before this change has no recorded block size and still picks its own when resumed.
- The gate counts host memory. VRAM is planned per render and per model context; it has no ledger of its own, and a real
  shortage lowers the swap batch.
- `memory_limit` in the settings is not used as a frame cap: the models alone can pass it, and the render would starve.
- Separate worker processes of a distributed render choose their own block size.
- Thread counts, affinity and disk checks are unchanged. Disk space is checked before a render and before joining parts.
- GPEN 1024 or 2048 on a small card can now be slow or run out of memory where it used to drop to a smaller size.

## Rollback

Revert the commit. The extra `stab_block` entry in part lists is then ignored.
