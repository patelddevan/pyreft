#!/usr/bin/env python3
"""Generate and submit a math ablation job to Wulver."""

import argparse
import shlex
import subprocess
from pathlib import Path


ROOT = Path("/course/2026/fall/ds/680/yl258/ddp47/peft-study")
LAUNCHER = ROOT / "nlp_wulver_pyreft_lora_loreft_forked.py"
TRAIN_SCRIPT = ROOT / "pyreft" / "examples" / "loreft" / "original_code" / "task_steer.py"
TRAIN_DATA = ROOT / "pyreft" / "examples" / "loreft" / "datasets" / "math_10k" / "train.json"
CONDA_ENV = ROOT / ".conda" / "wulver"
TOKEN_FILE = Path.home() / ".hf_token"
SBATCH_FILE = ROOT / "submit.slurm"
RESULTS_ROOT = ROOT / "results" / "pyreft_ablation_e3"

ACCOUNT = "2026-fall-ds-680-yl258-ddp47"
PARTITION = "course_gpu"
QOS = "course"
GPU_REQUEST = "gpu:a100_10g:1"
WALLTIME = "24:00:00"
MODEL_ID = "meta-llama/Llama-3.2-3B"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("zero_shot", "zero-shot", "lora", "loreft"),
        default="loreft",
        help="evaluation method; defaults to the existing LoReFT run",
    )
    parser.add_argument(
        "--component",
        choices=("block", "attn", "mlp", "both"),
        help="LoReFT component (required only when --method loreft)",
    )
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,up_proj,down_proj",
        help="comma-separated module names for LoRA",
    )
    args = parser.parse_args()

    if args.method == "loreft":
        args.component = args.component or "block"
    elif args.component is not None:
        parser.error("--component is only valid with --method loreft")
    if args.lora_rank <= 0 or args.lora_alpha <= 0:
        parser.error("--lora-rank and --lora-alpha must be positive")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be in [0, 1)")
    if not all(module.strip() for module in args.lora_target_modules.split(",")):
        parser.error("--lora-target-modules must contain comma-separated names")

    if not ROOT.is_dir():
        raise FileNotFoundError(f"Course project root does not exist: {ROOT}")
    required_files = [LAUNCHER, TRAIN_SCRIPT]
    if args.method not in ("zero_shot", "zero-shot"):
        required_files.append(TRAIN_DATA)
    for required in required_files:
        if not required.is_file():
            raise FileNotFoundError(
                f"Required project file is missing: {required}. "
                "Run the launcher's --prepare step first."
            )
    if not (CONDA_ENV / "bin" / "python").is_file():
        raise FileNotFoundError(
            f"Conda environment not found at {CONDA_ENV}. Create it before submitting."
        )
    if not TOKEN_FILE.is_file():
        raise FileNotFoundError(
            f"Private Hugging Face token file not found: {TOKEN_FILE}"
        )

    method = "zero_shot" if args.method == "zero-shot" else args.method
    job_name = "math-" + method
    if args.method == "loreft":
        job_name += "-" + args.component
    command = (
        f'python -u "{LAUNCHER}" --model "{MODEL_ID}" --method "{method}"'
    )
    if args.method == "loreft":
        command += f' --component "{args.component}"'
    elif args.method == "lora":
        command += (
            f" --lora-rank {args.lora_rank}"
            f" --lora-alpha {args.lora_alpha}"
            f" --lora-dropout {args.lora_dropout}"
            f" --lora-target-modules {shlex.quote(args.lora_target_modules)}"
        )

    if method in ("zero_shot", "lora"):
        slurm_dir = RESULTS_ROOT / method / "slurm"
        slurm_dir.mkdir(parents=True, exist_ok=True)
        sbatch_file = slurm_dir / "submit.slurm"
        slurm_output = slurm_dir / "%x.%j.out"
        slurm_error = slurm_dir / "%x.%j.err"
    elif method == "loreft" and args.component == "both":
        slurm_dir = RESULTS_ROOT / "e6_both" / "slurm"
        slurm_dir.mkdir(parents=True, exist_ok=True)
        sbatch_file = slurm_dir / "submit.slurm"
        slurm_output = slurm_dir / "%x.%j.out"
        slurm_error = slurm_dir / "%x.%j.err"
    else:
        sbatch_file = SBATCH_FILE
        slurm_output = Path("%x.%j.out")
        slurm_error = Path("%x.%j.err")

    job_script = f"""#!/bin/bash -l
#SBATCH --job-name={job_name}
#SBATCH --output={slurm_output}
#SBATCH --error={slurm_error}
#SBATCH --partition={PARTITION}
#SBATCH --account={ACCOUNT}
#SBATCH --qos={QOS}
#SBATCH --time={WALLTIME}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000M
#SBATCH --gres={GPU_REQUEST}

set -e
cd "{ROOT}"
module purge >/dev/null 2>&1
module load wulver
module load Miniforge3/24.11.3-0
conda activate "{CONDA_ENV}"
source "{TOKEN_FILE}"
srun --cpu-bind=none {command}
"""
    sbatch_file.write_text(job_script, encoding="utf-8")
    subprocess.run(
        ["sbatch", str(sbatch_file)],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
