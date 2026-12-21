"""Build the optional CPU decision helper on Linux from a verified local sdist."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
from subprocess import run
import tarfile
import tempfile

SDIST = "llama_cpp_python-0.3.38.tar.gz"
SHA256 = "0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f"
ROOT = Path(__file__).resolve().parents[1]


def build(archive: Path, jobs: int) -> None:
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Wrong SHA-256 for {SDIST}")
        stream.seek(0)
        with tempfile.TemporaryDirectory(prefix="blindspot-choice-") as tmp:
            with tarfile.open(fileobj=stream, mode="r:gz") as package:
                package.extractall(tmp, filter="data")
            src = Path(tmp) / "llama_cpp_python-0.3.38" / "vendor" / "llama.cpp"
            out = Path(tmp) / "build"
            options = [
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG",
                "-DCMAKE_C_FLAGS_RELEASE=-O2 -DNDEBUG",
                "-DCMAKE_CXX_COMPILER=g++",
                "-DGGML_NATIVE=ON",
                "-DGGML_OPENMP=ON",
                "-DGGML_CCACHE=OFF",
                "-DBUILD_SHARED_LIBS=ON",
                "-DLLAMA_BUILD_COMMON=OFF",
                "-DLLAMA_BUILD_TOOLS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_SERVER=OFF",
                "-DLLAMA_CURL=OFF",
                "-DLLAMA_OPENSSL=OFF",
                "-DCMAKE_BUILD_RPATH=$ORIGIN",
                "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON",
            ]
            run(["cmake", "-G", "Ninja", "-S", src, "-B", out, *options], check=True)
            run(["ninja", "-C", out, "-j", str(jobs), "llama"], check=True)
            libs = out / "bin"
            run([
                "g++", "-O2", "-std=c++17", "-I", src / "include", "-I", src / "ggml/include",
                ROOT / "scripts/choice.cpp", "-L", libs, "-lllama", "-lggml", "-lggml-base",
                "-Wl,-rpath,$ORIGIN", "-o", libs / "choice",
            ], check=True)
            dest = ROOT / "work/llama-runtime/bin"
            dest.mkdir(parents=True, exist_ok=True)
            for lib in libs.glob("lib*.so*"):
                if lib.name.endswith(".so") and lib.is_symlink():
                    continue
                shutil.copy2(lib, dest / lib.name)
            shutil.copy2(libs / "choice", dest / "choice")
            shutil.copy2(src / "LICENSE", dest / "llama.cpp-LICENSE")
            print(dest / "choice")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help=f"Local path to {SDIST}")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    build(args.archive, args.jobs)
