# Reproducing the test environment

The [test workflow](../.github/workflows/tests.yml) targets CPython 3.12 on Windows and Ubuntu. The [lockfile](../requirements/test-py312.txt) pins the runtime packages, `dev` and `decomposedharm` extras, transitive dependencies and setuptools. The workflow verifies the downloaded wheels against their hashes and installs this checkout without access to a package index.

## Run from a clean checkout

Start in the repository root with Python 3.12 on your path. Use a fresh virtual environment so previously installed packages cannot mask missing dependencies. On Linux or macOS, substitute `.venv/bin/python` for `.venv/Scripts/python.exe`.

```sh
python -I -m venv .venv
.venv/Scripts/python.exe -I -m pip install --require-hashes --only-binary=:all: -r requirements/test-py312.txt
.venv/Scripts/python.exe -I -m pip install --no-index --no-build-isolation --check-build-dependencies -e ".[dev,decomposedharm]"
.venv/Scripts/python.exe -I -m pip check
.venv/Scripts/python.exe -I -m blindspot_eval.cli --help
.venv/Scripts/python.exe -I -m pytest -q -ra --tb=short
```

The first install downloads wheels if they are missing from the pip cache. The clean-checkout tests use local fixtures and Inspect's scripted model. They need no API keys, GPU or benchmark downloads. Tests that depend on optional files under `data/raw/` report skips when those files are absent. CI sets `HF_HUB_OFFLINE=1` and `MPLBACKEND=Agg`.

## Refresh dependencies

Keep the package metadata in [pyproject.toml](../pyproject.toml) and the build backend requirement in [build.in](../requirements/build.in) aligned. Run the following in a separate Python 3.12 tooling environment from the repository root.

```sh
python -I -m pip install "uv==0.14.0"
uv pip compile pyproject.toml requirements/build.in --extra dev --extra decomposedharm --python-version 3.12 --universal --only-binary :all: --generate-hashes --output-file requirements/test-py312.txt
```

The compiler reuses existing pins when possible. For a targeted upgrade append `--upgrade-package PACKAGE` to the compile command. Review the diff and repeat the clean install and tests before accepting the updated lockfile.

To reproduce an experiment, also retain the source revision, exact Python version, operating system, model and data revisions, run settings and random seeds. A dependency lock alone cannot reproduce model outputs.

## Optional local CPU model

[choice.cpp](../scripts/choice.cpp) is a small, offline two-label classifier for a local decoder-only GGUF model. The following recipe uses Linux or WSL, Python 3.12+, GCC with OpenMP, CMake and Ninja. Run it from the repository root in a separate build environment. The compiler targets the current CPU.

```sh
python3 -m venv work/choice-tools
work/choice-tools/bin/python -I -m pip install --only-binary=:all: cmake==4.5.1 ninja==1.13.2
export PATH="$PWD/work/choice-tools/bin:$PATH"
mkdir -p work/llama-runtime
curl -fL https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz -o work/llama-runtime/llama_cpp_python-0.3.38.tar.gz
python -I scripts/build_choice.py work/llama-runtime/llama_cpp_python-0.3.38.tar.gz
```

The [builder](../scripts/build_choice.py) verifies the archive's SHA-256 (`0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f`) before extracting the vendored llama.cpp source. It builds the CPU libraries and driver in temporary storage. Keep the shared libraries alongside `work/llama-runtime/bin/choice`. Model weights are supplied separately.

```sh
printf '%s\n' 'Which number is even? A. 4 B. 5\nAnswer with A or B.' | work/llama-runtime/bin/choice "$MODEL_GGUF" A B 8 4096
```

The last two arguments specify threads and context length. Send one UTF-8 line per prompt, escaping backslashes as `\\` and embedded newlines as `\n`. Include the model's chat template in the prompt if needed. Each line gets a fresh context and a JSON response. `p_a` is the softmax probability of the first label conditional on the two supplied next-token choices. Both labels must be distinct single tokens. Log lines go to standard error. Reject a response with an `error` field when analyzing results.

## Replicate the model checks

The supplemental experiment uses the [official Qwen2.5 0.5B Instruct Q4_K_M weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) and its [chat template](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json). After building the helper, run these commands in the project environment. On Windows use the virtual environment's Python and HF executables. On Linux use a bubblewrap installation with unprivileged user namespaces. Model inference is local and its network namespace is isolated.

```sh
hf download Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_k_m.gguf --revision 9217f5db79a29953eb74d5343926648285ec7e67 --local-dir work/hf-model
python -I scripts/check_mosaic_model.py --out work/letters
python -I scripts/check_mosaic_model.py --words --out work/words
python -I scripts/check_mosaic_model.py --words --split validation --out work/word-validation
```

The script verifies the model's SHA-256 before each invocation. It queries each panel once, checks those selections with all three worker layouts, and separately presents the intended full boards for review in two answer orders. Each output directory must be new. Keep raw decisions and model logs local. The language model results are supplementary and never enter the main monitor fit.
