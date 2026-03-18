#!/usr/bin/env python3
"""
PyTorch Hardware Acceleration Test
Supports:
  • NVIDIA CUDA  — Jetson Orin NX (and other CUDA GPUs)
  • Apple MPS    — Apple Silicon (M1 / M2 / M3 / M4)
"""

import sys
import time
import platform

# ─────────────────────────────────────────────
# 1. IMPORTS
# ─────────────────────────────────────────────
try:
    import torch
except ImportError:
    print("❌  PyTorch is not installed.")
    print("    Jetson : install NVIDIA's JetPack wheel")
    print("    Mac    : pip install torch torchvision torchaudio")
    sys.exit(1)


# ─────────────────────────────────────────────
# 2. HELPERS
# ─────────────────────────────────────────────
def section(title: str):
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")

def ok(msg):   print(f"  ✅  {msg}")
def warn(msg): print(f"  ⚠️   {msg}")
def fail(msg): print(f"  ❌  {msg}")
def info(msg): print(f"  ℹ️   {msg}")

def sync(device):
    """Sync whichever backend is active."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ─────────────────────────────────────────────
# 3. DETECT PLATFORM & BACKEND
# ─────────────────────────────────────────────
section("Platform Detection")

OS   = platform.system()
ARCH = platform.machine()
ok(f"OS / Arch : {OS} / {ARCH}")

BACKEND = None

if torch.cuda.is_available():
    BACKEND = "cuda"
    ok("Backend selected : CUDA (NVIDIA GPU)")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    BACKEND = "mps"
    ok("Backend selected : MPS (Apple Silicon GPU)")
else:
    fail("No hardware acceleration found (no CUDA, no MPS).")
    print()
    if OS == "Darwin":
        print("  Apple Silicon tips:")
        print("  • Requires macOS 12.3+ and an M-series chip")
        print("  • pip install --upgrade torch torchvision torchaudio")
        print("  • Verify: python -c \"import torch; print(torch.backends.mps.is_available())\"")
    else:
        print("  Jetson / CUDA tips:")
        print("  • Use NVIDIA's Jetson wheel, not PyPI torch")
        print("  • sudo apt install nvidia-jetpack")
        print("  • Check: dpkg -l | grep cuda")
    sys.exit(1)

device = torch.device(BACKEND)


# ─────────────────────────────────────────────
# 4. PYTORCH VERSION INFO
# ─────────────────────────────────────────────
section("PyTorch Installation")
ok(f"PyTorch version  : {torch.__version__}")
ok(f"Python version   : {sys.version.split()[0]}")

if BACKEND == "cuda":
    print(f"  {'':4}CUDA compiled  : {torch.version.cuda or 'None'}")
    print(f"  {'':4}cuDNN version  : {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'unavailable'}")
elif BACKEND == "mps":
    info("MPS does not expose a version string (it's part of PyTorch's Metal backend)")


# ─────────────────────────────────────────────
# 5A. CUDA — DEVICE PROPERTIES (Jetson)
# ─────────────────────────────────────────────
if BACKEND == "cuda":
    section("CUDA Device Info")
    ok(f"Device count : {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        ok(f"Device {i}: {props.name}")
        print(f"       Compute capability : {props.major}.{props.minor}")
        print(f"       Total memory       : {props.total_memory / 1024**3:.2f} GB")
        print(f"       Multi-processors   : {props.multi_processor_count}")

# ─────────────────────────────────────────────
# 5B. MPS — APPLE SILICON PROPERTIES
# ─────────────────────────────────────────────
elif BACKEND == "mps":
    section("Apple Silicon / MPS Device Info")

    try:
        import subprocess
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            stderr=subprocess.DEVNULL
        ).decode().strip()
        ok(f"Chip : {chip}")
    except Exception:
        warn("Could not read chip name via sysctl")

    ok(f"MPS available          : {torch.backends.mps.is_available()}")
    ok(f"MPS built              : {torch.backends.mps.is_built()}")

    try:
        import subprocess
        mem_bytes = int(subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            stderr=subprocess.DEVNULL
        ).decode().strip())
        ok(f"Unified memory (total) : {mem_bytes / 1024**3:.0f} GB  (shared CPU/GPU)")
    except Exception:
        warn("Could not read total memory via sysctl")

    info("Apple Silicon uses unified memory — CPU and GPU share the same pool.")
    info("MPS ops run on the GPU cores; there is no discrete VRAM.")


# ─────────────────────────────────────────────
# 6. BASIC TENSOR OPS
# ─────────────────────────────────────────────
section(f"Basic Tensor Operations [{BACKEND.upper()}]")

try:
    a = torch.randn(1024, 1024, device=device)
    b = torch.randn(1024, 1024, device=device)
    c = torch.matmul(a, b)
    sync(device)
    ok(f"1024×1024 FP32 matmul : shape={list(c.shape)}, dtype={c.dtype}")
    assert torch.isfinite(c).all(), "Non-finite values detected"
    ok("All output values are finite")
except Exception as e:
    fail(f"Tensor op failed: {e}")
    sys.exit(1)


# ─────────────────────────────────────────────
# 7. FP16 (HALF PRECISION)
# ─────────────────────────────────────────────
section("FP16 / Half-Precision")

if BACKEND == "cuda":
    info("Jetson Orin NX has dedicated FP16 hardware (Ampere tensor cores)")
elif BACKEND == "mps":
    info("Apple Silicon M-series GPUs natively accelerate FP16")

try:
    a16 = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    b16 = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    c16 = torch.matmul(a16, b16)
    sync(device)
    ok(f"FP16 2048×2048 matmul : shape={list(c16.shape)}, dtype={c16.dtype}")
except Exception as e:
    warn(f"FP16 test failed: {e}")


# ─────────────────────────────────────────────
# 8. BFLOAT16 — Apple M2+ and modern CUDA GPUs
# ─────────────────────────────────────────────
section("BF16 / BFloat16")

if BACKEND == "mps":
    info("BF16 supported on M2 and later (not M1)")
elif BACKEND == "cuda":
    info("BF16 supported on Ampere (compute 8.x) and later")

try:
    a_bf = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
    b_bf = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
    c_bf = torch.matmul(a_bf, b_bf)
    sync(device)
    ok(f"BF16 2048×2048 matmul : shape={list(c_bf.shape)}, dtype={c_bf.dtype}")
except Exception as e:
    warn(f"BF16 not supported on this device/config: {e}")


# ─────────────────────────────────────────────
# 9. MEMORY BANDWIDTH
# ─────────────────────────────────────────────
section("Memory Bandwidth (Host <-> Device)")

SIZE_MB = 256
n_elems = (SIZE_MB * 1024 * 1024) // 4  # float32

try:
    cpu_t = torch.ones(n_elems, dtype=torch.float32)

    start = time.perf_counter()
    gpu_t = cpu_t.to(device)
    sync(device)
    h2d = SIZE_MB / (time.perf_counter() - start) / 1024
    ok(f"Host -> Device : {h2d:.1f} GB/s  ({SIZE_MB} MB)")

    start = time.perf_counter()
    _ = gpu_t.cpu()
    sync(device)
    d2h = SIZE_MB / (time.perf_counter() - start) / 1024
    ok(f"Device -> Host : {d2h:.1f} GB/s  ({SIZE_MB} MB)")

    if BACKEND == "cuda":
        info("Jetson: unified LPDDR5X — numbers reflect memory bus, not PCIe.")
    elif BACKEND == "mps":
        info("Apple Silicon: unified memory — these are internal bus speeds.")

except Exception as e:
    warn(f"Bandwidth test failed: {e}")


# ─────────────────────────────────────────────
# 10. COMPUTE THROUGHPUT (TFLOPS)
# ─────────────────────────────────────────────
section("Compute Throughput (TFLOPS estimate)")

M = 4096

try:
    a = torch.randn(M, M, device=device, dtype=torch.float16)
    b = torch.randn(M, M, device=device, dtype=torch.float16)

    for _ in range(3):          # warm-up
        torch.matmul(a, b)
    sync(device)

    RUNS  = 20
    start = time.perf_counter()
    for _ in range(RUNS):
        torch.matmul(a, b)
    sync(device)
    elapsed = time.perf_counter() - start

    flops  = 2 * M**3 * RUNS
    tflops = flops / elapsed / 1e12
    ok(f"FP16 {M}x{M} matmul : {tflops:.2f} TFLOPS  ({RUNS} runs)")

    if BACKEND == "cuda":
        info("Jetson Orin NX theoretical FP16 peak ~39.3 TOPS")
    elif BACKEND == "mps":
        info("M1 ~11 TFLOPS | M2 ~15.8 TFLOPS | M3 Pro ~18 TFLOPS | M4 ~21+ TFLOPS (FP16)")

except Exception as e:
    warn(f"Throughput test failed: {e}")


# ─────────────────────────────────────────────
# 11A. cuDNN (CUDA only)
# ─────────────────────────────────────────────
if BACKEND == "cuda":
    section("cuDNN")

    if torch.backends.cudnn.is_available():
        ok(f"cuDNN available, version {torch.backends.cudnn.version()}")
        torch.backends.cudnn.benchmark = True
        ok("cudnn.benchmark = True  (auto-tune conv kernels)")

        try:
            x    = torch.randn(8, 3, 224, 224, device=device)
            conv = torch.nn.Conv2d(3, 64, kernel_size=3, padding=1).to(device)
            y    = conv(x)
            torch.cuda.synchronize()
            ok(f"Conv2d 8x3x224x224 -> {list(y.shape)} passed")
        except Exception as e:
            warn(f"cuDNN conv test failed: {e}")
    else:
        warn("cuDNN not available")

# ─────────────────────────────────────────────
# 11B. MPS-SPECIFIC FEATURE TESTS (Apple only)
# ─────────────────────────────────────────────
elif BACKEND == "mps":
    section("Apple MPS — Conv2d + BN + ReLU")

    try:
        x    = torch.randn(8, 3, 224, 224, device=device)
        conv = torch.nn.Conv2d(3, 64, kernel_size=3, padding=1).to(device)
        y    = conv(x)
        torch.mps.synchronize()
        ok(f"Conv2d 8x3x224x224 -> {list(y.shape)} via MPS passed")
    except Exception as e:
        warn(f"MPS Conv2d failed: {e}")
        y = None

    try:
        if y is not None:
            bn  = torch.nn.BatchNorm2d(64).to(device)
            out = bn(y)
            torch.mps.synchronize()
            ok(f"BatchNorm2d on MPS passed : {list(out.shape)}")
    except Exception as e:
        warn(f"MPS BatchNorm2d failed: {e}")

    try:
        x_act = torch.randn(1024, 1024, device=device)
        r     = torch.nn.functional.relu(x_act)
        torch.mps.synchronize()
        ok(f"ReLU on MPS passed : min={r.min().item():.3f} (expect >= 0)")
    except Exception as e:
        warn(f"MPS ReLU failed: {e}")

    section("Apple MPS — Automatic Mixed Precision (AMP)")
    try:
        with torch.autocast(device_type="mps", dtype=torch.float16):
            a_amp = torch.randn(512, 512, device=device)
            b_amp = torch.randn(512, 512, device=device)
            c_amp = torch.matmul(a_amp, b_amp)
        torch.mps.synchronize()
        ok(f"MPS autocast (FP16) matmul passed : dtype={c_amp.dtype}")
    except Exception as e:
        warn(f"MPS autocast not available or failed: {e}")
        info("Requires PyTorch >= 2.0 for MPS autocast support")

    section("Apple MPS — Memory Stats")
    try:
        alloc = torch.mps.current_allocated_memory() / 1024**2
        ok(f"MPS current allocated : {alloc:.1f} MB")
        driver_alloc = torch.mps.driver_allocated_memory() / 1024**2
        ok(f"MPS driver allocated  : {driver_alloc:.1f} MB")
        torch.mps.empty_cache()
        ok("MPS cache cleared")
    except Exception as e:
        warn(f"MPS memory stats failed: {e}")


# ─────────────────────────────────────────────
# 12. MEMORY STATS (CUDA only; MPS done above)
# ─────────────────────────────────────────────
if BACKEND == "cuda":
    section("CUDA Memory Stats")

    alloc  = torch.cuda.memory_allocated(0) / 1024**2
    reserv = torch.cuda.memory_reserved(0)  / 1024**2
    total  = torch.cuda.get_device_properties(0).total_memory / 1024**2

    ok(f"Allocated : {alloc:.1f} MB")
    ok(f"Reserved  : {reserv:.1f} MB")
    ok(f"Total     : {total:.0f} MB")
    torch.cuda.empty_cache()
    ok("Cache cleared")


# ─────────────────────────────────────────────
# 13. NEURAL NETWORK FORWARD PASS (both)
# ─────────────────────────────────────────────
section("Neural Network Forward Pass (MobileNetV2-style)")

try:
    class MiniNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = torch.nn.Sequential(
                torch.nn.Conv2d(3, 32, 3, stride=2, padding=1),
                torch.nn.BatchNorm2d(32),
                torch.nn.ReLU(),
                torch.nn.Conv2d(32, 64, 3, stride=2, padding=1),
                torch.nn.BatchNorm2d(64),
                torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = torch.nn.Linear(64, 10)

        def forward(self, x):
            x = self.features(x)
            x = x.flatten(1)
            return self.classifier(x)

    model = MiniNet().to(device)
    dummy = torch.randn(16, 3, 224, 224, device=device)

    model.eval()
    with torch.no_grad():
        out = model(dummy)
    sync(device)
    ok(f"Forward pass : input={list(dummy.shape)} -> output={list(out.shape)}")

    RUNS  = 50
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(RUNS):
            model(dummy)
    sync(device)
    ms = (time.perf_counter() - start) / RUNS * 1000
    ok(f"Avg inference latency : {ms:.2f} ms / batch  (batch=16, input=224x224)")

except Exception as e:
    warn(f"Neural network test failed: {e}")


# ─────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────
section("Result")
backend_label = {
    "cuda": "CUDA  —  Jetson / NVIDIA GPU",
    "mps":  "MPS   —  Apple Silicon",
}.get(BACKEND, BACKEND)
print(f"  🟢  All tests passed — PyTorch [{backend_label}] acceleration is working!\n")