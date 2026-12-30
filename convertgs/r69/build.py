"""Build the native R69 libraries using the same CUDA toolkit as J6."""

import os
import subprocess
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME

HERE = Path(__file__).resolve().parent
LIBRARIES = ("attn58", "sparse42", "metric12", "impact18", "peers18", "features20", "packed20")


def main():
    if not CUDA_HOME or not torch.cuda.is_available():
        raise RuntimeError("R69 requires a CUDA GPU, CUDA PyTorch and a CUDA toolkit.")
    major, minor = torch.cuda.get_device_capability()
    if major < 7:
        raise RuntimeError("R69 co-visibility reductions require CUDA compute capability >= 7.0")
    compiler = ["-ccbin", os.environ["CXX"]] if "CXX" in os.environ else []
    nvcc = str(Path(CUDA_HOME) / "bin/nvcc")
    build = HERE / "_build"
    build.mkdir(exist_ok=True)
    for i, module in enumerate(LIBRARIES, 1):
        print(f"[{i}/{len(LIBRARIES)}] Building {module} for sm_{major}{minor}", flush=True)
        dest = build / (module + ".so")
        part = build / f"{module}.{os.getpid()}.part"
        try:
            subprocess.run(
                [
                    nvcc,
                    *compiler,
                    "-std=c++17",
                    f"-arch=sm_{major}{minor}",
                    "-O3",
                    "--use_fast_math",
                    "-Xcompiler",
                    "-fPIC",
                    "-shared",
                    "-I",
                    str(HERE.parent / "j6"),
                    str(HERE / f"{module}.cu"),
                    "-o",
                    str(part),
                ],
                check=True,
            )
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
