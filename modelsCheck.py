#!/usr/bin/env python3
"""
PyTorch Model Import & Inference Test
Tests: MobileNetV3, MobileNetV4*, ResNet, VGG
Targets: Jetson Orin NX (CUDA) | Apple Silicon (MPS) | CPU fallback

* MobileNetV4 requires torchvision >= 0.20 or timm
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
    print("❌  PyTorch not installed. See test_pytorch_jetson.py for setup tips.")
    sys.exit(1)

try:
    import torchvision
    import torchvision.models as tvm
except ImportError:
    print("❌  torchvision not installed.")
    print("    pip install torchvision")
    sys.exit(1)

# Optional: timm for MobileNetV4
try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


# ─────────────────────────────────────────────
# 2. HELPERS
# ─────────────────────────────────────────────
def section(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")

def ok(msg):   print(f"  ✅  {msg}")
def warn(msg): print(f"  ⚠️   {msg}")
def fail(msg): print(f"  ❌  {msg}")
def info(msg): print(f"  ℹ️   {msg}")

def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

def fmt_params(model: torch.nn.Module) -> str:
    n = sum(p.numel() for p in model.parameters())
    return f"{n/1e6:.1f}M params"

def benchmark(model: torch.nn.Module, dummy: torch.Tensor,
              device: torch.device, runs: int = 30) -> float:
    """Returns avg latency in ms."""
    model.eval()
    with torch.no_grad():
        # warm-up
        for _ in range(5):
            model(dummy)
        sync(device)
        start = time.perf_counter()
        for _ in range(runs):
            model(dummy)
        sync(device)
    return (time.perf_counter() - start) / runs * 1000


# ─────────────────────────────────────────────
# 3. DEVICE SELECTION
# ─────────────────────────────────────────────
section("Device Selection")

OS   = platform.system()
ARCH = platform.machine()
ok(f"OS / Arch        : {OS} / {ARCH}")
ok(f"PyTorch          : {torch.__version__}")
ok(f"torchvision      : {torchvision.__version__}")
ok(f"timm             : {timm.__version__ if HAS_TIMM else 'not installed'}")

if torch.cuda.is_available():
    device = torch.device("cuda")
    props  = torch.cuda.get_device_properties(0)
    ok(f"Backend          : CUDA — {props.name}")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
    ok("Backend          : MPS — Apple Silicon")
else:
    device = torch.device("cpu")
    warn("No GPU found — running on CPU (results will be slow)")

info(f"Running all models on : {device}")

# Standard ImageNet dummy input — batch of 4
BATCH    = 4
dummy_in = torch.randn(BATCH, 3, 224, 224, device=device)

# Results table accumulated for summary
results: list[dict] = []


# ─────────────────────────────────────────────
# 4. RUNNER FUNCTION
# ─────────────────────────────────────────────
def run_model(name: str, model: torch.nn.Module,
              input_tensor: torch.Tensor,
              runs: int = 30,
              extra_notes: str = ""):
    """Load to device, run inference, benchmark, record result."""
    try:
        model = model.to(device)
        model.eval()

        # Single forward pass check
        with torch.no_grad():
            out = model(input_tensor)
        sync(device)

        shape_ok = list(out.shape) == [BATCH, 1000]
        n_params  = fmt_params(model)
        latency   = benchmark(model, input_tensor, device, runs)
        fps       = (BATCH * 1000) / latency   # images/sec

        ok(f"{name:<28} {n_params:<14} output={list(out.shape)}  "
           f"{latency:6.1f} ms/batch  {fps:6.0f} img/s"
           + (f"  [{extra_notes}]" if extra_notes else ""))

        results.append({
            "name": name, "params": n_params,
            "ms": latency, "fps": fps, "status": "ok"
        })

    except Exception as e:
        fail(f"{name:<28} FAILED — {e}")
        results.append({"name": name, "status": "fail", "error": str(e)})


# ─────────────────────────────────────────────
# 5. MOBILENET V3
# ─────────────────────────────────────────────
section("MobileNet V3")
info("torchvision.models — Small and Large variants")

run_model(
    "MobileNetV3-Small",
    tvm.mobilenet_v3_small(weights=None),
    dummy_in,
    extra_notes="~2.5M params"
)
run_model(
    "MobileNetV3-Large",
    tvm.mobilenet_v3_large(weights=None),
    dummy_in,
    extra_notes="~5.4M params"
)


# ─────────────────────────────────────────────
# 6. MOBILENET V4  (torchvision >= 0.20 or timm)
# ─────────────────────────────────────────────
section("MobileNet V4")

# Check torchvision native support (added in 0.20 / PyTorch 2.4 release cycle)
TV_MAJOR, TV_MINOR = [int(x) for x in torchvision.__version__.split(".")[:2]]
HAS_TV_MNV4 = (TV_MAJOR, TV_MINOR) >= (0, 20) and hasattr(tvm, "mobilenet_v4_conv_small")

if HAS_TV_MNV4:
    info("torchvision native MobileNetV4 detected")
    for variant, builder in [
        ("MobileNetV4-Conv-Small",  tvm.mobilenet_v4_conv_small),
        ("MobileNetV4-Conv-Medium", tvm.mobilenet_v4_conv_medium),
        ("MobileNetV4-Conv-Large",  tvm.mobilenet_v4_conv_large),
    ]:
        run_model(variant, builder(weights=None), dummy_in)

elif HAS_TIMM:
    info("torchvision < 0.20 — using timm for MobileNetV4")

    timm_variants = [
        ("MobileNetV4-Conv-Small",   "mobilenetv4_conv_small.e2400_r224_in1k"),
        ("MobileNetV4-Conv-Medium",  "mobilenetv4_conv_medium.e500_r224_in1k"),
        ("MobileNetV4-Conv-Large",   "mobilenetv4_conv_large.e600_r384_in1k"),
        ("MobileNetV4-Hybrid-Medium","mobilenetv4_hybrid_medium.e200_r256_in12k"),
    ]

    for label, timm_name in timm_variants:
        try:
            m = timm.create_model(timm_name, pretrained=False, num_classes=1000)
            # timm hybrid models may need 256 or 384 input
            h = m.default_cfg.get("input_size", (3, 224, 224))[1]
            inp = torch.randn(BATCH, 3, h, h, device=device) if h != 224 else dummy_in
            run_model(label, m, inp, extra_notes=f"timm / input {h}x{h}")
        except Exception as e:
            fail(f"{label:<28} FAILED — {e}")

else:
    warn("MobileNetV4 not available:")
    info("  Option A — upgrade torchvision:  pip install -U torchvision  (needs >= 0.20)")
    info("  Option B — install timm:          pip install timm")


# ─────────────────────────────────────────────
# 7. RESNET
# ─────────────────────────────────────────────
section("ResNet")
info("Classic family: ResNet-18 / 34 / 50 / 101 / 152")

for name, builder in [
    ("ResNet-18",  tvm.resnet18),
    ("ResNet-34",  tvm.resnet34),
    ("ResNet-50",  tvm.resnet50),
    ("ResNet-101", tvm.resnet101),
    ("ResNet-152", tvm.resnet152),
]:
    run_model(name, builder(weights=None), dummy_in)


# ─────────────────────────────────────────────
# 8. VGG
# ─────────────────────────────────────────────
section("VGG")
info("VGG-11 / 13 / 16 / 19 (with and without batch norm)")
info("Note: VGG is large (~140M params) — expect slower inference on edge devices")

for name, builder in [
    ("VGG-11",       tvm.vgg11),
    ("VGG-11-BN",    tvm.vgg11_bn),
    ("VGG-13",       tvm.vgg13),
    ("VGG-13-BN",    tvm.vgg13_bn),
    ("VGG-16",       tvm.vgg16),
    ("VGG-16-BN",    tvm.vgg16_bn),
    ("VGG-19",       tvm.vgg19),
    ("VGG-19-BN",    tvm.vgg19_bn),
]:
    run_model(name, builder(weights=None), dummy_in)


# ─────────────────────────────────────────────
# 9. BONUS — EFFICIENT MODERN ALTERNATIVES
#    (lightweight; good comparison baseline)
# ─────────────────────────────────────────────
section("Bonus — EfficientNet & RegNet (torchvision)")
info("Good edge-deployment comparison models")

for name, builder in [
    ("EfficientNet-B0", tvm.efficientnet_b0),
    ("EfficientNet-B1", tvm.efficientnet_b1),
    ("RegNet-Y-400MF",  tvm.regnet_y_400mf),
    ("RegNet-Y-800MF",  tvm.regnet_y_800mf),
]:
    try:
        run_model(name, builder(weights=None), dummy_in)
    except AttributeError:
        warn(f"{name} not in this torchvision version (needs >= 0.11)")


# ─────────────────────────────────────────────
# 10. SUMMARY TABLE
# ─────────────────────────────────────────────
section("Summary")

passed = [r for r in results if r["status"] == "ok"]
failed = [r for r in results if r["status"] == "fail"]

print(f"\n  {'Model':<28} {'Params':<14} {'ms/batch':>10} {'img/s':>8}")
print(f"  {'─'*28} {'─'*14} {'─'*10} {'─'*8}")
for r in passed:
    print(f"  {r['name']:<28} {r['params']:<14} {r['ms']:>9.1f}  {r['fps']:>7.0f}")

if failed:
    print(f"\n  Failed ({len(failed)}):")
    for r in failed:
        print(f"    ✗ {r['name']} — {r.get('error', 'unknown error')}")

print(f"\n  Passed : {len(passed)}/{len(results)}   |   "
      f"Device : {device}   |   Batch size : {BATCH}")

# Highlight fastest / slowest among passed
if passed:
    best  = min(passed, key=lambda r: r["ms"])
    worst = max(passed, key=lambda r: r["ms"])
    print(f"  Fastest : {best['name']}  ({best['ms']:.1f} ms/batch)")
    print(f"  Slowest : {worst['name']}  ({worst['ms']:.1f} ms/batch)")

print()
if len(failed) == 0:
    print("  🟢  All models imported and ran successfully.\n")
else:
    print(f"  🟡  {len(passed)} models passed, {len(failed)} failed. See above for details.\n")