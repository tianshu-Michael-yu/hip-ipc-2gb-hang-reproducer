#!/usr/bin/env python3
"""
REPRODUCER: hipIpcOpenMemHandle hangs for allocations >= 2GB on ROCm

BUG SUMMARY:
  hipIpcOpenMemHandle() hangs indefinitely when opening an IPC handle for
  a GPU allocation that is >= 2^31 bytes (2 GiB). Allocations < 2^31 bytes
  work correctly. This is a signed 32-bit integer overflow bug in HIP's
  IPC implementation.

OBSERVED BEHAVIOR:
  Size        Bytes           Result
  ─────────── ─────────────── ──────
  2047 MiB    2,146,435,072   PASS
  2048 MiB    2,147,483,648   HANG  ← exactly 2^31 = INT32_MIN as signed
  2049 MiB    2,148,532,224   HANG
  4096 MiB    4,294,967,296   PASS  ← wraps to 0 as uint32

ENVIRONMENT:
  - AMD Instinct MI325X
  - ROCm 7.1 (HIP 7.1.25424)
  - PyTorch 2.10.0+rocm7.1
  - Driver: amdgpu

REPRODUCER STEPS:
  1. Process A: hipMalloc(2 GiB) → hipIpcGetMemHandle → send handle
  2. Process B: hipIpcOpenMemHandle(handle) → HANGS FOREVER

NOTES:
  - No Ray or complex framework needed — plain multiprocessing reproduces it
  - The hang is in hipIpcOpenMemHandle, NOT hipMalloc or hipIpcGetMemHandle
  - Producer process completes successfully; only consumer hangs
  - Both processes are on the same GPU (device 0)
  - hipMalloc itself works fine with 2GB+ allocations
  - Bug is specific to the IPC open path

USAGE:
  python hip_ipc_2gb_hang_reproducer.py              # Quick test (2047 vs 2048 MB)
  python hip_ipc_2gb_hang_reproducer.py --full        # Full sweep
  python hip_ipc_2gb_hang_reproducer.py --size 2048   # Single size test
"""

import argparse
import ctypes
import ctypes.util
import multiprocessing as mp
import os
import sys
import time

HIP_SUCCESS = 0
MAGIC_BYTE = 0xAB


class hipIpcMemHandle_t(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 128)]


def _load_hip():
    """Load the HIP runtime library."""
    for name in [ctypes.util.find_library("amdhip64"), "libamdhip64.so"]:
        if name:
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
    raise RuntimeError("Cannot find libamdhip64.so — is ROCm installed?")


def _hip_check(ret, name="HIP call"):
    if ret != HIP_SUCCESS:
        raise RuntimeError(f"{name} returned error {ret}")


def _producer(device_id, alloc_size, handle_queue, done_event):
    """
    Producer process:
      - Initialize PyTorch CUDA context (as in production)
      - hipMalloc the requested size
      - hipMemset with magic byte
      - hipIpcGetMemHandle → send handle bytes to consumer
      - Wait for done signal, then free
    """
    try:
        import torch
        torch.cuda.set_device(device_id)
        # Force CUDA context initialization
        _ = torch.zeros(1, device=f"cuda:{device_id}")

        hip = _load_hip()
        _hip_check(hip.hipSetDevice(ctypes.c_int(device_id)), "hipSetDevice")

        ptr = ctypes.c_void_p()
        _hip_check(
            hip.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(alloc_size)),
            f"hipMalloc({alloc_size})",
        )
        _hip_check(
            hip.hipMemset(ptr, ctypes.c_int(MAGIC_BYTE),
                          ctypes.c_size_t(alloc_size)),
            "hipMemset",
        )
        _hip_check(hip.hipDeviceSynchronize(), "hipDeviceSynchronize")

        handle = hipIpcMemHandle_t()
        _hip_check(
            hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr),
            "hipIpcGetMemHandle",
        )

        handle_queue.put(bytes(handle.reserved))

        # Keep allocation alive until consumer is done
        done_event.wait(timeout=120)
        _hip_check(hip.hipFree(ptr), "hipFree")

    except Exception as e:
        handle_queue.put(None)
        print(f"  Producer ERROR: {e}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc()


def _consumer(device_id, handle_bytes, result_queue):
    """
    Consumer process:
      - Initialize PyTorch CUDA context
      - Reconstruct IPC handle from bytes
      - hipIpcOpenMemHandle → THIS HANGS for alloc >= 2^31
      - Verify data, close handle
    """
    try:
        import torch
        torch.cuda.set_device(device_id)
        _ = torch.zeros(1, device=f"cuda:{device_id}")

        hip = _load_hip()
        _hip_check(hip.hipSetDevice(ctypes.c_int(device_id)), "hipSetDevice")

        handle = hipIpcMemHandle_t()
        ctypes.memmove(ctypes.byref(handle), handle_bytes, 128)

        ptr = ctypes.c_void_p()
        t0 = time.time()
        ret = hip.hipIpcOpenMemHandle(
            ctypes.byref(ptr), handle, ctypes.c_uint(1)  # hipIpcMemLazyEnablePeerAccess
        )
        elapsed = time.time() - t0

        if ret != HIP_SUCCESS:
            result_queue.put(f"FAIL (hipIpcOpenMemHandle error {ret}, {elapsed:.1f}s)")
            return

        # Verify the magic byte
        buf = (ctypes.c_ubyte * 1)()
        _hip_check(
            hip.hipMemcpy(buf, ptr, ctypes.c_size_t(1), ctypes.c_int(2)),
            "hipMemcpy",
        )
        _hip_check(hip.hipIpcCloseMemHandle(ptr), "hipIpcCloseMemHandle")

        if buf[0] == MAGIC_BYTE:
            result_queue.put(f"PASS ({elapsed:.1f}s)")
        else:
            result_queue.put(f"FAIL (data mismatch: got 0x{buf[0]:02X}, "
                             f"expected 0x{MAGIC_BYTE:02X})")

    except Exception as e:
        result_queue.put(f"FAIL ({e})")
        import traceback
        traceback.print_exc()


def run_test(device_id, alloc_size_mb, timeout):
    """Run a single IPC test with the given allocation size."""
    alloc_size = alloc_size_mb * 1024 * 1024

    ctx = mp.get_context("spawn")
    handle_queue = ctx.Queue()
    done_event = ctx.Event()

    # Start producer
    prod = ctx.Process(
        target=_producer,
        args=(device_id, alloc_size, handle_queue, done_event),
    )
    prod.start()

    # Get IPC handle
    try:
        handle_bytes = handle_queue.get(timeout=30)
    except Exception:
        done_event.set()
        prod.terminate()
        prod.join()
        return "FAIL (producer timeout)"

    if handle_bytes is None:
        done_event.set()
        prod.join()
        return "FAIL (producer error)"

    # Start consumer
    result_queue = ctx.Queue()
    cons = ctx.Process(
        target=_consumer,
        args=(device_id, handle_bytes, result_queue),
    )
    cons.start()
    cons.join(timeout=timeout)

    if cons.is_alive():
        result = "HANG (timeout)"
        cons.terminate()
        cons.join(5)
        if cons.is_alive():
            cons.kill()
            cons.join()
    elif not result_queue.empty():
        result = result_queue.get_nowait()
    else:
        result = "FAIL (no result)"

    # Cleanup producer
    done_event.set()
    prod.join(timeout=10)
    if prod.is_alive():
        prod.kill()
        prod.join()

    return result


def main():
    mp.set_start_method("spawn", force=True)
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description="Reproducer: hipIpcOpenMemHandle hangs for allocations >= 2GB"
    )
    parser.add_argument("--timeout", type=int, default=20,
                        help="Seconds before declaring HANG (default: 20)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--size", type=int, default=None,
                        help="Test a single allocation size in MiB")
    parser.add_argument("--full", action="store_true",
                        help="Run full sweep from 1024 to 4096 MiB")
    args = parser.parse_args()

    import torch
    print("=" * 70)
    print("hipIpcOpenMemHandle — 2GB hang reproducer")
    print("=" * 70)
    print(f"PyTorch:  {torch.__version__}")
    print(f"HIP:      {torch.version.hip}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"Device:   {args.device}")
    print(f"Timeout:  {args.timeout}s")
    print()

    if args.size:
        sizes = [args.size]
    elif args.full:
        sizes = [1024, 1536, 1792, 2047, 2048, 2049, 2560, 3072, 4096]
    else:
        # Quick test: just below and at the boundary
        sizes = [2047, 2048]

    print(f"{'Size (MiB)':<12} {'Bytes':<18} {'int32 interpretation':<24} {'Result'}")
    print("-" * 70)

    for size_mb in sizes:
        size_bytes = size_mb * 1024 * 1024
        # Show how this looks as signed int32
        int32_val = ctypes.c_int32(size_bytes & 0xFFFFFFFF).value
        if int32_val >= 0:
            int32_str = f"+{int32_val:,}"
        else:
            int32_str = f"{int32_val:,}"

        sys.stdout.write(f"{size_mb:<12} {size_bytes:<18,} {int32_str:<24} ")
        sys.stdout.flush()

        t0 = time.time()
        result = run_test(args.device, size_mb, args.timeout)
        elapsed = time.time() - t0
        print(f"{result}")

    print()
    print("ANALYSIS:")
    print("  hipIpcOpenMemHandle hangs for allocations where the byte count")
    print("  >= 2^31 (0x80000000). This strongly suggests an internal signed")
    print("  int32 cast in HIP's IPC implementation. When the size is")
    print("  interpreted as a negative number, an internal operation")
    print("  (likely a synchronization or memory mapping step) loops or")
    print("  deadlocks indefinitely.")
    print()
    print("  At 4 GiB (2^32), the lower 32 bits wrap to 0, which may take")
    print("  a different code path (e.g., no-op for size 0), hence PASS.")
    print()


if __name__ == "__main__":
    main()
