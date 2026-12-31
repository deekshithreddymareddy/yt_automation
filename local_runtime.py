"""Project paths, offline settings, and Windows CUDA DLL discovery. No model loads."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
_DLL_HANDLES: list = []  # Keep handles alive; closing them removes DLL search paths.


def offline() -> None:
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['DO_NOT_TRACK'] = '1'


def executable(name: str) -> str:
    local = sorted((ROOT / '.tools' / 'ffmpeg').glob(f'**/{name}.exe'))
    if local:
        return str(local[-1])
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f'{name} is missing. Run setup.ps1 first.')
    return found


def prepare_cuda() -> None:
    """Expose the cuBLAS/cuDNN DLLs shipped in the cu128 Windows Torch wheel.

    CTranslate2 has its own CUDA kernels; a Torch pass alone does not prove that
    CTranslate2 works. gpu_test.py checks both with actual GPU operations.
    """
    if os.name != 'nt':
        return
    spec = importlib.util.find_spec('torch')
    if spec is None or spec.origin is None:
        raise RuntimeError('CUDA Torch wheel missing. Run setup.ps1.')
    dll_dir = Path(spec.origin).parent / 'lib'
    for pattern in ('cublas64_12.dll', 'cudnn64_9.dll'):
        if not (dll_dir / pattern).exists():
            raise RuntimeError(f'Missing {pattern} in {dll_dir}; reinstall the cu128 Torch wheel.')
    os.environ['PATH'] = str(dll_dir) + os.pathsep + os.environ.get('PATH', '')
    _DLL_HANDLES.append(os.add_dll_directory(str(dll_dir)))
    # Torch arranges dependencies for its DLLs on Windows. No tensors/models here.
    import torch  # noqa: F401

