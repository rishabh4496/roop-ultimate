# V5 P7D support matrix

Recorded 2026-12-23 on branch `v5-p7d-readiness`. This replaces the 2026-12-21 version (in git history, commit `1d1e851`; `P7D.json` pins that text). It is a pre-optimization record, not a release certification.

"Seen working" means a render or test ran there. It does not mean the profile is qualified: no profile has a 600-frame counterbalanced A/B with null controls on this code.

## Machines and providers

| Profile | Status | Evidence | Not covered |
|---|---|---|---|
| Windows 11 x64 (build 26300), RTX 4070 desktop 12 GB | **Seen working, not qualified** | Earlier V5 stages rendered 1280x720 scenes on it (P4C: 240 frames per scene group, P6A: 120 frames) | 600-frame A/B, soak, real video, other media sizes |
| Windows x64, RTX 3060 Laptop 6 GB | **UNVERIFIED** | none | everything; do not copy 4070 or desktop 3060 results |
| Windows x64, CPU only (CI) | Automated baseline, non-GPU | `.github/workflows/ci.yml`; local results in the readiness receipt | GPU, models, live backend |
| Linux x64 (CI) | Automated baseline, non-GPU and mock browser tests | `ci.yml` | install, GPU, live backend |
| Linux NVIDIA or AMD | **UNVERIFIED** | none | native install, smoke, performance |
| Windows AMD / DirectML | **UNVERIFIED** | none | native smoke, actual provider and fallback |
| macOS / CoreML | **UNVERIFIED** | none | native smoke |
| Multi-GPU | **UNVERIFIED** | none | separate receipt per device |

## The 4070 profile as measured

| Field | Value |
|---|---|
| OS / architecture | Windows 11 Pro build 26300, AMD64 |
| GPU class / driver | NVIDIA GeForce RTX 4070, 12282 MiB, driver 621.40 (no device UUID recorded) |
| System memory | 31.7 GB |
| Memory budget (AGENTS.md tier 11.5-15.5 GB) | 2/2/2 session pools, stabilisation cap 4096 MB |
| Package ABI | Python 3.10.18, torch 2.7.0+cu128 (CUDA 12.8), onnxruntime 1.23.2, tensorrt_cu12 10.9.0.34 |
| Providers available | TensorRT, CUDA, CPU. Available is not the same as admitted: see `PRECISION_POLICY.md` |
| Video encode | ffmpeg 2026-05-13 build with h264_nvenc, hevc_nvenc, av1_nvenc, libx264 |
| Model / licence profile | Owner-local approvals (20 files) for this PC only |
| Actual provider fallback | none: the P8A check ran on TensorRT and CUDA ([P8A.md](P8A.md)) |

## Models and licence profile

| Profile | Status |
|---|---|
| Strict-free swap chain | **BLOCKED**: no swapper plus recognition pair is admitted (P1A). The registry has 103 `BLOCKED_UNKNOWN`, 15 `BLOCKED_INCOMPATIBLE`, 8 `CANDIDATE`, 0 `STRICT_FREE` |
| Owner-local | 20 exact files approved on this PC, including `inswapper_128`, `hyperswap_1a_256`, `face_occluder`. Not a licence to redistribute |
| Swap models that cannot run here | 26 of the 30 listed (P5E); the Models screen marks them |
| `xseg_3.onnx` in the separate `face_engine` server | Refused by admission; one test fails for this reason |

## Product capabilities

| Capability | Status |
|---|---|
| React UI 2.0 | Lint, types, build, offline scan, render checks and mock browser tests: see the receipt |
| Live backend with authorised media | **UNVERIFIED** (`test:e2e:live` not run; it needs the owner's permission step) |
| Fresh install, offline install on a clean machine | **UNVERIFIED** |
| Update and rollback | Unit tests pass; Update refuses until a publisher key and trust store exist. No live update run |
| Provenance receipts | Unit and route tests pass; no completed real job was signed and served end to end |
