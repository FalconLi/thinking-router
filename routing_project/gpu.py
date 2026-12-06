"""Resolve the selected GPU and inspect only its compute processes."""

import os
import subprocess
import sys


def selected_gpu_uuid():
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device or "," in device:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one allocated GPU index or UUID")
    gpu_uuid = subprocess.check_output(
        ["nvidia-smi", "--id", device, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).strip()
    if len(gpu_uuid.splitlines()) != 1:
        raise RuntimeError("Expected one selected GPU")
    return gpu_uuid


def gpu_processes(gpu_uuid):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    return [
        {"gpu_uuid": fields[0].strip(), "pid": int(fields[1])}
        for line in output.splitlines()
        if len(fields := line.split(",")) == 2 and fields[0].strip() == gpu_uuid
    ]


def selected_gpu(require_idle=True):
    gpu_uuid = selected_gpu_uuid()
    if require_idle and (processes := gpu_processes(gpu_uuid)):
        raise RuntimeError(f"Selected GPU is occupied: {processes}")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; "
            "assert torch.cuda.is_bf16_supported(), 'BF16 support required'; "
            "print({'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__})",
        ],
        check=True,
    )
    return gpu_uuid
