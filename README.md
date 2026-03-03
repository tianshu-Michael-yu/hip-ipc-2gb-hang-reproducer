# hipIpcOpenMemHandle Hang for Allocations >= 2 GiB

## Bug Summary

`hipIpcOpenMemHandle()` **hangs indefinitely** when opening an IPC handle for a GPU memory allocation that is **>= 2^31 bytes (2 GiB)**. Allocations below this threshold work correctly.

## Observed Behavior

| Size (MiB) | Bytes | Signed int32 cast | Result |
|------------|-------|-------------------|--------|
| 1024 | 1,073,741,824 | +1,073,741,824 | PASS |
| 1536 | 1,610,612,736 | +1,610,612,736 | PASS |
| 1792 | 1,879,048,192 | +1,879,048,192 | PASS |
| 2047 | 2,146,435,072 | +2,146,435,072 | PASS |
| **2048** | **2,147,483,648** | **-2,147,483,648 (INT32_MIN)** | **HANG** |
| 2049 | 2,148,532,224 | -2,146,435,072 | HANG |
| 2560 | 2,684,354,560 | -1,610,612,736 | HANG |
| 3072 | 3,221,225,472 | -1,073,741,824 | HANG |
| **4096** | **4,294,967,296** | **0 (wraps to 0)** | **PASS** |

## Root Cause Hypothesis

The data strongly suggests a **signed 32-bit integer overflow** inside HIP's IPC implementation:

1. **Exact 2^31 boundary**: everything below 2,147,483,648 bytes works; at exactly 2,147,483,648 bytes (`0x80000000`) and above, the call hangs. This is exactly where a `size_t` → signed `int` (or `int32_t`) cast produces a negative value.

2. **All values in [2^31, 2^32) hang**: 2048, 2049, 2560, and 3072 MiB all hang. Interpreted as signed int32, these are all negative.

3. **4 GiB (2^32) passes again**: 4,294,967,296 bytes = `0x1_0000_0000`. If truncated to 32 bits, the lower 32 bits are `0x0000_0000` (zero). A zero-size likely takes an early-return / no-op path, avoiding the hang.

Somewhere inside `hipIpcOpenMemHandle`, the allocation size appears to be cast from `size_t` (64-bit) to a signed 32-bit integer. When the size is in the range [2^31, 2^32), the signed interpretation is negative, causing an internal operation (likely a synchronization barrier, memory mapping loop, or size validation) to enter an infinite wait or loop.

## Reproducer Details

The reproducer is minimal — no frameworks required beyond PyTorch (for GPU context initialization) and the system's `libamdhip64.so`:

1. **Process A (producer)**: `hipMalloc(N bytes)` → `hipIpcGetMemHandle()` → sends 128-byte handle to Process B
2. **Process B (consumer)**: receives handle → `hipIpcOpenMemHandle()` → **HANGS when N >= 2^31**

Key observations:
- `hipMalloc` succeeds for all sizes (the allocation itself is fine)
- `hipIpcGetMemHandle` succeeds for all sizes (producing the handle is fine)
- Only `hipIpcOpenMemHandle` hangs — the consumer side
- Both processes are on the same GPU, same node
- The hang is **not** specific to Ray, vLLM, or any framework — plain Python `multiprocessing` reproduces it

## Environment

- **GPU**: AMD Instinct MI325X
- **ROCm**: 7.1 (HIP 7.1.25424)
- **PyTorch**: 2.10.0+rocm7.1
- **Driver**: amdgpu
- **OS**: Linux 6.8.0

## How to Run

### Prerequisites

- AMD GPU with ROCm 7.1 installed (provides `libamdhip64.so`)
- [uv](https://docs.astral.sh/uv/) package manager

### Setup and Run

```bash
# Install dependencies (just PyTorch ROCm)
uv sync

# Quick test (2047 MiB vs 2048 MiB)
uv run python hip_ipc_2gb_hang_reproducer.py

# Full sweep (1024 → 4096 MiB)
uv run python hip_ipc_2gb_hang_reproducer.py --full

# Single size test
uv run python hip_ipc_2gb_hang_reproducer.py --size 2048

# On a Slurm cluster
sbatch run.slurm
```

### Expected Output

```
======================================================================
hipIpcOpenMemHandle — 2GB hang reproducer
======================================================================
PyTorch:  2.10.0+rocm7.1
HIP:      7.1.25424
  GPU 0: AMD Instinct MI325X
Device:   0
Timeout:  20s

Size (MiB)   Bytes              int32 interpretation     Result
----------------------------------------------------------------------
2047         2,146,435,072      +2,146,435,072           PASS (0.0s)
2048         2,147,483,648      -2,147,483,648           HANG (timeout)
```

## Impact

This bug affects any application that uses HIP IPC to share GPU memory allocations of 2 GiB or larger across processes, such as:
- ML training frameworks transferring model weights between trainer and inference workers
- Multi-process GPU pipelines with large shared buffers

### Workaround

Cap IPC buffer sizes to below 2 GiB (e.g., 2047 MiB) to avoid triggering the overflow.
