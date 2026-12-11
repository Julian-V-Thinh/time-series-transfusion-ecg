#!/usr/bin/env python3
"""
    python setup_a100.py                  # setup chuẩn
    python setup_a100.py --flash-attn     # thêm flash-attn (build lâu 5-15 phút)
    python setup_a100.py --force          # bỏ qua check "phải là A100"
    python setup_a100.py --venv /content/.venv --extra "wandb lightning"

Sau khi xong:
    source /content/.venv/bin/activate && source /content/.venv/train_env.sh
    hoặc: /content/.venv/bin/python train.py


hardware:
  tier: high
  accelerator: A100
  min_vram_gb: 40

training:
  precision: bf16
  batch_size: 128
  gradient_accumulation_steps: 1
  num_workers: 8
  pin_memory: true
  persistent_workers: true

runtime:
  checkpoint_interval: 5
  evaluation_interval: 5


"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

PY_VERSION = "3.11"

# Gói nền tảng cho training LLM / deep learning
BASE_PACKAGES = [
    "numpy", "scipy", "pandas", "scikit-learn", "tqdm", "einops", "safetensors",
    "transformers", "datasets", "accelerate", "peft", "trl", "bitsandbytes",
    "sentencepiece", "tokenizers", "huggingface_hub[hf_transfer]",
    "tensorboard", "ipykernel",
]

C = {"g": "\033[92m", "y": "\033[93m", "r": "\033[91m", "b": "\033[94m", "0": "\033[0m"}


def log(msg, c="b"):
    print(f"{C[c]}{msg}{C['0']}", flush=True)


def run(cmd, check=True, capture=False, env=None):
    """Chạy lệnh, in ra lệnh trước khi chạy."""
    if isinstance(cmd, str):
        cmd_list = cmd
        shell = True
    else:
        cmd_list = [str(x) for x in cmd]
        shell = False
    print(f"$ {cmd if shell else ' '.join(cmd_list)}", flush=True)
    return subprocess.run(
        cmd_list, shell=shell, check=check, env=env,
        capture_output=capture, text=True,
    )


def sh_out(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# 1. Kiểm tra phần cứng
# --------------------------------------------------------------------------- #
def check_hardware(force: bool) -> dict:
    log("\n[1/6] Kiểm tra phần cứng", "g")
    if not shutil.which("nvidia-smi"):
        log("Không tìm thấy nvidia-smi. Hãy chọn Runtime > Change runtime type > A100 GPU.", "r")
        sys.exit(1)

    q = sh_out("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap "
               "--format=csv,noheader,nounits")
    if not q:
        log("nvidia-smi chạy lỗi - GPU chưa được cấp.", "r")
        sys.exit(1)

    first = q.splitlines()[0].split(",")
    name, mem_mb, driver, cc = [x.strip() for x in first]
    n_gpu = len(q.splitlines())
    cuda_ver = re.search(r"CUDA Version:\s*([\d.]+)", sh_out("nvidia-smi")) or None
    cuda_ver = cuda_ver.group(1) if cuda_ver else "?"

    cpu = os.cpu_count()
    mem = sh_out("free -g | awk '/Mem:/ {print $2}'")
    disk = shutil.disk_usage("/content" if Path("/content").exists() else "/")
    info = dict(
        gpu=name, n_gpu=n_gpu, vram_gb=round(int(mem_mb) / 1024, 1), driver=driver,
        cuda_driver=cuda_ver, compute_cap=cc, cpu=cpu, ram_gb=mem,
        disk_free_gb=round(disk.free / 2**30, 1),
        in_colab=Path("/content").exists() and "COLAB_GPU" in os.environ or Path("/content").exists(),
    )

    print(f"  GPU          : {name} x{n_gpu} ({info['vram_gb']} GB VRAM)")
    print(f"  Compute cap  : {cc}  (A100 = 8.0)")
    print(f"  Driver / CUDA: {driver} / {cuda_ver}")
    print(f"  CPU / RAM    : {cpu} cores / {mem} GB")
    print(f"  Disk trống   : {info['disk_free_gb']} GB")

    if "A100" not in name:
        msg = f"GPU hiện tại là '{name}', không phải A100."
        if force:
            log(f"  CẢNH BÁO: {msg} (--force nên tiếp tục)", "y")
        else:
            log(f"  {msg} Đổi runtime sang A100 hoặc chạy lại với --force.", "r")
            sys.exit(1)
    else:
        log("  OK: đã có A100 (bf16, TF32, FlashAttention-2 đều được hỗ trợ).", "g")

    if info["disk_free_gb"] < 30:
        log("  CẢNH BÁO: disk trống < 30 GB, dễ thiếu chỗ cho model/checkpoint.", "y")
    return info


# --------------------------------------------------------------------------- #
# 2. Cài uv
# --------------------------------------------------------------------------- #
def ensure_uv() -> str:
    log("\n[2/6] Kiểm tra / cài uv", "g")
    uv = shutil.which("uv")
    if not uv:
        run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv"])
        uv = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    log(f"  uv: {sh_out(f'{uv} --version')}", "g")
    return uv


# --------------------------------------------------------------------------- #
# 3. Tạo venv Python 3.11
# --------------------------------------------------------------------------- #
def create_venv(uv: str, venv: Path):
    log(f"\n[3/6] Tạo venv Python {PY_VERSION} tại {venv}", "g")
    if (venv / "bin" / "python").exists():
        ver = sh_out(f"{venv}/bin/python -c 'import sys;print(sys.version_info[:2])'")
        if f"3, {PY_VERSION.split('.')[1]}" in ver:
            log("  venv đã tồn tại với Python 3.11, dùng lại.", "y")
            return
        shutil.rmtree(venv)
    # uv sẽ tự tải Python 3.11 nếu máy chưa có
    run([uv, "venv", str(venv), "--python", PY_VERSION, "--seed"])


# --------------------------------------------------------------------------- #
# 4. Cài PyTorch (đúng bản CUDA theo driver) + các gói
# --------------------------------------------------------------------------- #
def pick_cuda_tag(driver: str) -> str:
    """Chọn wheel CUDA theo driver (driver mới chạy được wheel CUDA cũ hơn)."""
    try:
        major = int(driver.split(".")[0])
    except ValueError:
        major = 525
    if major >= 570:
        return "cu128"
    if major >= 550:
        return "cu124"
    if major >= 525:
        return "cu121"
    return "cu118"


def install_packages(uv: str, venv: Path, info: dict, flash_attn: bool, extra: list):
    log("\n[4/6] Cài PyTorch + thư viện training", "g")
    py = str(venv / "bin" / "python")
    tag = pick_cuda_tag(info["driver"])
    log(f"  Driver {info['driver']} -> dùng wheel PyTorch {tag}", "y")

    env = os.environ.copy()
    env["UV_HTTP_TIMEOUT"] = "300"
    env["UV_LINK_MODE"] = "copy"  # tránh warning hardlink trên Colab

    run([uv, "pip", "install", "--python", py, "torch", "torchvision", "torchaudio",
         "--index-url", f"https://download.pytorch.org/whl/{tag}"], env=env)
    run([uv, "pip", "install", "--python", py, *BASE_PACKAGES, *extra], env=env)

    if flash_attn:
        log("  Cài flash-attn (build từ source, có thể mất 5-15 phút)...", "y")
        run([uv, "pip", "install", "--python", py, "ninja", "packaging", "wheel", "setuptools"], env=env)
        r = run([uv, "pip", "install", "--python", py, "flash-attn", "--no-build-isolation"],
                env=env, check=False)
        if r.returncode != 0:
            log("  flash-attn lỗi; dùng attn_implementation='sdpa' (đã tối ưu trên A100).", "y")


# --------------------------------------------------------------------------- #
# 5. Tối ưu môi trường
# --------------------------------------------------------------------------- #
def write_env(venv: Path):
    log("\n[5/6] Ghi cấu hình môi trường tối ưu cho A100", "g")
    env_file = venv / "train_env.sh"
    env_file.write_text(textwrap.dedent("""\
        # Source file này trước khi train: source train_env.sh
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export TOKENIZERS_PARALLELISM=false
        export HF_HUB_ENABLE_HF_TRANSFER=1
        export NVIDIA_TF32_OVERRIDE=1
        export CUDA_DEVICE_MAX_CONNECTIONS=1
        export OMP_NUM_THREADS=$(nproc)
        export TORCH_CUDNN_V8_API_ENABLED=1
        # export HF_HOME=/content/drive/MyDrive/hf_cache   # nếu muốn cache lên Drive
        # export WANDB_API_KEY=...
    """))
    # Đăng ký kernel để chọn trong notebook
    run([str(venv / "bin" / "python"), "-m", "ipykernel", "install", "--user",
         "--name", "train311", "--display-name", f"Python {PY_VERSION} (uv train)"], check=False)
    log(f"  Đã ghi {env_file}", "g")


# --------------------------------------------------------------------------- #
# 6. Verify: GPU, bf16, TF32, benchmark matmul
# --------------------------------------------------------------------------- #
VERIFY_CODE = r'''
import time, torch, platform
print(f"  Python {platform.python_version()} | torch {torch.__version__} | CUDA {torch.version.cuda}")
assert torch.cuda.is_available(), "torch không thấy GPU!"
p = torch.cuda.get_device_properties(0)
print(f"  Device: {p.name} | {p.total_memory/2**30:.1f} GB | SM {p.major}.{p.minor}")
print(f"  bf16 supported: {torch.cuda.is_bf16_supported()}")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

def bench(dtype, n=8192, it=20):
    a = torch.randn(n, n, device="cuda", dtype=dtype); b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3): a @ b
    torch.cuda.synchronize(); t = time.time()
    for _ in range(it): a @ b
    torch.cuda.synchronize(); dt = time.time() - t
    return 2 * n**3 * it / dt / 1e12

print(f"  Matmul bf16: {bench(torch.bfloat16):.0f} TFLOPS (A100 kỳ vọng ~200-260)")
print(f"  Matmul fp16: {bench(torch.float16):.0f} TFLOPS")
print(f"  Matmul fp32+TF32: {bench(torch.float32):.0f} TFLOPS (kỳ vọng ~100+)")

import torch.nn.functional as F
q = torch.randn(4, 16, 2048, 64, device="cuda", dtype=torch.bfloat16)
F.scaled_dot_product_attention(q, q, q, is_causal=True); print("  SDPA (flash backend): OK")

for mod in ["transformers", "datasets", "accelerate", "peft", "trl", "bitsandbytes", "flash_attn"]:
    try:
        m = __import__(mod); print(f"  {mod:13s} {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        print(f"  {mod:13s} -- không có ({type(e).__name__})")
'''


def verify(venv: Path):
    log("\n[6/6] Kiểm tra cuối (verify)", "g")
    tmp = Path("/tmp/_verify_gpu.py")
    tmp.write_text(VERIFY_CODE)
    r = run([str(venv / "bin" / "python"), str(tmp)], check=False)
    if r.returncode != 0:
        log("Verify thất bại, xem log phía trên.", "r")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="Setup Colab A100 training env (uv + py3.11)")
    ap.add_argument("--venv", default="/content/.venv" if Path("/content").exists() else ".venv")
    ap.add_argument("--flash-attn", action="store_true", help="cài flash-attn (build lâu)")
    ap.add_argument("--force", action="store_true", help="cho phép chạy trên GPU không phải A100")
    ap.add_argument("--extra", default="", help='gói bổ sung, vd: "wandb lightning"')
    ap.add_argument("--skip-install", action="store_true", help="chỉ check phần cứng + verify")
    args = ap.parse_args()

    t0 = time.time()
    venv = Path(args.venv).resolve()
    info = check_hardware(args.force)
    if not args.skip_install:
        uv = ensure_uv()
        create_venv(uv, venv)
        install_packages(uv, venv, info, args.flash_attn, args.extra.split())
        write_env(venv)
    verify(venv)

    log(f"\nHoàn tất sau {time.time() - t0:.0f}s. Sẵn sàng training trên {info['gpu']}.", "g")
    print(textwrap.dedent(f"""
        Cách dùng:
          source {venv}/train_env.sh
          {venv}/bin/python train.py
        Hoặc: chạy qua accelerate
          {venv}/bin/accelerate launch train.py
        Gợi ý A100: dùng bf16=True, attn_implementation="flash_attention_2" (hoặc "sdpa"),
        torch.compile(model), gradient checkpointing nếu thiếu VRAM.
    """))


if __name__ == "__main__":
    main()
