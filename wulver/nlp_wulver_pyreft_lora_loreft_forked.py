#!/usr/bin/env python3
"""Run math ablation experiments from the configured NJIT Wulver project root.

One-time setup (in the intended Python environment):
    python nlp_wulver_pyreft_lora_loreft_forked.py --prepare

Run with --method zero_shot, --method lora, or --method loreft. LoReFT accepts
--component block|attn|mlp|both. Then export HF_TOKEN before submitting to
Wulver's course_gpu partition with one A100 10GB MIG instance. The token must
have access to the gated model. Do not put the token in this file.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path("/course/2026/fall/ds/680/yl258/ddp47/peft-study")
PYREFT_ROOT = ROOT / "pyreft"
LOREFT_ROOT = PYREFT_ROOT / "examples" / "loreft"
TRAIN_SCRIPT = LOREFT_ROOT / "original_code" / "task_steer.py"
DATASET_SCRIPT = LOREFT_ROOT / "load_datasets.sh"
DATASET_ROOT = LOREFT_ROOT / "datasets"
LEGACY_DATASET_ROOT = LOREFT_ROOT / "dataset"
HF_CACHE_ROOT = ROOT / ".cache" / "huggingface"
OUTPUT_ROOT = ROOT / "results" / "pyreft_ablation_e3"
DEFAULT_MODEL = "meta-llama/Llama-3.2-3B"


def run(command, *, cwd, env=None):
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def ensure_upstream_compatibility():
    task_source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    old_pad_assignment = "tokenizer.pad_token = tokenizer.unk_token"
    new_pad_assignment = (
        "tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token"
    )
    if new_pad_assignment not in task_source:
        if task_source.count(old_pad_assignment) != 1:
            raise RuntimeError(
                f"Could not locate the tokenizer pad-token assignment in {TRAIN_SCRIPT}"
            )
        task_source = task_source.replace(old_pad_assignment, new_pad_assignment, 1)

    old_parameter_print = "    reft_model.print_trainable_parameters()"
    new_parameter_print = (
        "    # Parameter count is reported later via count_parameters."
    )
    if old_parameter_print in task_source:
        if task_source.count(old_parameter_print) != 1:
            raise RuntimeError(
                f"Found multiple trainable-parameter print calls in {TRAIN_SCRIPT}"
            )
        task_source = task_source.replace(
            old_parameter_print, new_parameter_print, 1
        )
    elif new_parameter_print not in task_source:
        raise RuntimeError(
            f"Could not locate the trainable-parameter print call in {TRAIN_SCRIPT}"
        )

    data_source = (LOREFT_ROOT / "original_code" / "data.py").read_text(
        encoding="utf-8"
    )
    old_attention_mask = (
        '            result["attention_mask"].append('
        '(result["input_ids"][-1] != tokenizer.pad_token_id).int())'
    )
    new_attention_mask = (
        "            # Mask the synthetic pad only; EOS may also be the pad token.\n"
        '            attention_mask = torch.ones_like(result["input_ids"][-1])\n'
        "            attention_mask[0] = 0\n"
        '            result["attention_mask"].append(attention_mask)'
    )
    if new_attention_mask not in data_source:
        if data_source.count(old_attention_mask) != 2:
            raise RuntimeError(
                "Could not safely patch the math dataset padding mask in "
                f"{LOREFT_ROOT / 'original_code' / 'data.py'}"
            )
        data_source = data_source.rsplit(old_attention_mask, 1)
        data_source = new_attention_mask.join(data_source)

    old_dataset_path = '            data_path = f"./datasets/{dataset}/{split}.json"'
    new_dataset_path = (
        "            dataset_root = os.path.join("
        "os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "
        '"datasets")\n'
        '            data_path = os.path.join(dataset_root, dataset, f"{split}.json")'
    )
    if new_dataset_path not in data_source:
        if data_source.count(old_dataset_path) != 1:
            raise RuntimeError(
                "Could not safely locate the relative math dataset path in "
                f"{LOREFT_ROOT / 'original_code' / 'data.py'}"
            )
        data_source = data_source.replace(old_dataset_path, new_dataset_path, 1)

    trainer_path = LOREFT_ROOT / "original_code" / "trainer.py"
    trainer_source = trainer_path.read_text(encoding="utf-8")
    old_checkpoint_loader = (
        "    def _load_from_checkpoint(self, resume_from_checkpoint, model):"
    )
    new_checkpoint_loader = (
        "    def _load_from_checkpoint(self, resume_from_checkpoint, "
        "model=None, **kwargs):"
    )
    if new_checkpoint_loader not in trainer_source:
        if trainer_source.count(old_checkpoint_loader) != 1:
            raise RuntimeError(
                "Could not safely patch the ReftTrainer checkpoint loader in "
                f"{trainer_path}"
            )
        trainer_source = trainer_source.replace(
            old_checkpoint_loader, new_checkpoint_loader, 1
        )

    task_path = TRAIN_SCRIPT
    data_path = LOREFT_ROOT / "original_code" / "data.py"
    task_path.write_text(task_source, encoding="utf-8")
    data_path.write_text(data_source, encoding="utf-8")
    trainer_path.write_text(trainer_source, encoding="utf-8")


def prepare():
    """Clone/install the project and prepare its local training datasets."""
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {ROOT}")

    if not PYREFT_ROOT.exists():
        run(
            [
                "git",
                "clone",
                "--depth=1",
                "https://github.com/patelddevan/pyreft.git",
                str(PYREFT_ROOT),
            ],
            cwd=ROOT,
        )

    if not TRAIN_SCRIPT.is_file() or not DATASET_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Expected the pyreft project and LoReFT scripts under {PYREFT_ROOT}"
        )

    if not DATASET_ROOT.exists():
        if LEGACY_DATASET_ROOT.is_dir():
            LEGACY_DATASET_ROOT.rename(DATASET_ROOT)
        else:
            run(["bash", str(DATASET_SCRIPT)], cwd=LOREFT_ROOT)
            if not LEGACY_DATASET_ROOT.is_dir():
                raise FileNotFoundError(
                    "Dataset setup completed without creating the expected "
                    f"directory: {LEGACY_DATASET_ROOT}"
                )
            # data.py opens ./datasets; load_datasets.sh creates ./dataset.
            LEGACY_DATASET_ROOT.rename(DATASET_ROOT)

    train_data = DATASET_ROOT / "math_10k" / "train.json"
    if not train_data.is_file():
        raise FileNotFoundError(f"Expected math training data at {train_data}")

    ensure_upstream_compatibility()
    run(
        [sys.executable, "-m", "pip", "install", "-e", "."],
        cwd=PYREFT_ROOT,
    )
    import importlib.util

    if importlib.util.find_spec("peft") is None:
        run([sys.executable, "-m", "pip", "install", "peft"], cwd=ROOT)
    print("Preparation complete. Submit this script as a Wulver GPU job.")


def check_runtime(require_training_data=True):
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {ROOT}")
    if not TRAIN_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Training script not found: {TRAIN_SCRIPT}. Run with --prepare first."
        )
    if require_training_data and not (
        DATASET_ROOT / "math_10k" / "train.json"
    ).is_file():
        raise FileNotFoundError(
            f"Math dataset not found under {DATASET_ROOT}. Run with --prepare first."
        )
    if not os.environ.get("HF_TOKEN"):
        raise EnvironmentError(
            "HF_TOKEN is not set. Export your Hugging Face access token before "
            "submitting the job; interactive login is not used."
        )

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Submit the script to Wulver's course_gpu partition "
            "with one GPU allocated."
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "These experiments support one GPU; request exactly one GPU in Slurm."
        )
    gpu_name = torch.cuda.get_device_name(0)
    if "A100" not in gpu_name.upper():
        raise RuntimeError(f"Expected a Wulver A100, but CUDA reports: {gpu_name}")
    print(f"Using {gpu_name}", flush=True)


def train(model_name, component):
    check_runtime()
    ensure_upstream_compatibility()

    HF_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HF_HOME"] = str(HF_CACHE_ROOT)
    env["HF_DATASETS_CACHE"] = str(HF_CACHE_ROOT / "datasets")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    run_output_root = (
        OUTPUT_ROOT / "e6_both" if component == "both" else OUTPUT_ROOT
    )
    output_dir = os.path.relpath(run_output_root, start=LOREFT_ROOT)
    command = [
        sys.executable,
        "-u",
        str(TRAIN_SCRIPT),
        "-task",
        "math",
        "-component",
        component,
        "-type",
        "ConditionedSourceLowRankRotatedSpaceIntervention",
        "-model",
        model_name,
        "-dtype",
        "bfloat16",
        "-seed",
        "42",
        "-l",
        "all",
        "-r",
        "8",
        "-p",
        "f7+l7",
        "-e",
        "3",
        "-lr",
        "9e-4",
        "-gradient_accumulation_steps",
        "16",
        "-batch_size",
        "1",
        "-eval_batch_size",
        "1",
        "-dropout",
        "0.00",
        "-test_split",
        "test",
        "-nt",
        "-sw",
        "-wu",
        "0.1",
        "-gd",
    ]
    if component != "both":
        command.append("-resume")
    command.extend(["-save_model", "-output_dir", output_dir])
    run(command, cwd=LOREFT_ROOT, env=env)


def runtime_environment(require_training_data=True):
    check_runtime(require_training_data=require_training_data)
    ensure_upstream_compatibility()
    HF_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE_ROOT)
    os.environ["HF_DATASETS_CACHE"] = str(HF_CACHE_ROOT / "datasets")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return os.environ.copy()


class GenerationOnlyModel:
    """Adapt a plain Transformers model to the upstream evaluation helper."""

    def __init__(self, model):
        self.model = model

    def generate(self, **kwargs):
        base_inputs = kwargs.pop("base")
        kwargs.pop("unit_locations", None)
        kwargs.pop("intervene_on_prompt", None)
        kwargs.setdefault("num_beams", 1)
        return None, self.model.generate(**base_inputs, **kwargs)


def load_math_split(
    tokenizer,
    model_config,
    dataset_name,
    split,
    train_on_inputs=False,
    cutoff_len=None,
):
    sys.path.insert(0, str(LOREFT_ROOT / "original_code"))
    from data import reformat_by_task
    from datasets import Dataset
    from task_config import task_config

    data, source_dataset, _ = reformat_by_task(
        task="math",
        dataset=dataset_name,
        task_prompt_template=task_config["math"]["task_prompt_template"],
        trigger_tokens=task_config["math"]["trigger_tokens"],
        tokenizer=tokenizer,
        max_length=511 if cutoff_len is None else cutoff_len - 1,
        position="f7+l7",
        layers=list(range(model_config.num_hidden_layers)),
        train_on_inputs=train_on_inputs,
        use_normalized_template=True,
        share_weights=True,
        split=split,
        seed=42,
        test_split="test",
    )
    dataset = Dataset.from_dict(data)
    return dataset, source_dataset


def evaluate_math_model(model, tokenizer, run_name, run_dir, trainable_parameters):
    sys.path.insert(0, str(LOREFT_ROOT / "original_code"))
    from task_config import task_config
    from trainer import compute_metrics

    tokenizer.padding_side = "right"
    eval_results = {"n_params": trainable_parameters}
    generation_model = GenerationOnlyModel(model)

    for dataset_name in task_config["math"]["eval_datasets"]:
        eval_dataset, source_dataset = load_math_split(
            tokenizer, model.config, dataset_name, "test"
        )
        generations, stats = compute_metrics(
            task="math",
            dataset_name=dataset_name,
            intervenable=generation_model,
            tokenizer=tokenizer,
            eval_dataset=eval_dataset,
            data_items=source_dataset,
            trigger_tokens=task_config["math"]["trigger_tokens"],
            run_name=run_name,
            batch_size=1,
            split="test",
            greedy_decoding=True,
        )
        eval_results.update(stats)
        with (run_dir / f"{dataset_name}_test_outputs.json").open(
            "w", encoding="utf-8"
        ) as result_file:
            json.dump(generations, result_file, indent=2)

    with (run_dir / "eval_results.json").open("w", encoding="utf-8") as result_file:
        json.dump(eval_results, result_file, indent=2)
    return eval_results


def run_zero_shot(model_name):
    env = runtime_environment(require_training_data=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    if tokenizer.pad_token is None:
        raise RuntimeError("The tokenizer must define an unk_token or eos_token.")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        cache_dir=env["HF_HOME"],
    )
    model.eval()

    run_name = "zero_shot.seed42"
    run_dir = OUTPUT_ROOT / "zero_shot" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    results = evaluate_math_model(model, tokenizer, run_name, run_dir, 0)
    with (run_dir / "run_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(
            {"method": "zero_shot", "model": model_name, "seed": 42},
            config_file,
            indent=2,
        )
    print(results, flush=True)


def run_lora(
    model_name,
    rank,
    alpha,
    dropout,
    target_modules,
):
    env = runtime_environment()
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as error:
        raise RuntimeError(
            "PEFT is required for LoRA. Run this launcher's --prepare step."
        ) from error

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    if tokenizer.pad_token is None:
        raise RuntimeError("The tokenizer must define an unk_token or eos_token.")
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        cache_dir=env["HF_HOME"],
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset, _ = load_math_split(
        tokenizer,
        model.config,
        "math_10k",
        "train",
        train_on_inputs=False,
        cutoff_len=256,
    )
    train_dataset = train_dataset.remove_columns(
        [name for name in train_dataset.column_names if name not in {
            "input_ids", "attention_mask", "labels"
        }]
    )
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        padding="longest",
    )
    run_name = f"lora.r{rank}.a{alpha}.seed42"
    run_dir = OUTPUT_ROOT / "lora" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "run_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(
            {
                "method": "lora",
                "model": model_name,
                "seed": 42,
                "rank": rank,
                "alpha": alpha,
                "dropout": dropout,
                "target_modules": target_modules,
                "epochs": 3,
                "learning_rate": 3e-4,
                "per_device_train_batch_size": 2,
                "gradient_accumulation_steps": 8,
                "effective_batch_size": 16,
                "cutoff_len": 256,
                "lr_scheduler_type": "linear",
                "warmup_steps": 100,
                "weight_decay": 0.0,
                "optimizer": "adamw_torch",
                "train_on_inputs": False,
                "gradient_checkpointing": True,
                "gradient_checkpointing_use_reentrant": False,
            },
            config_file,
            indent=2,
        )
    training_args = TrainingArguments(
        output_dir=str(run_dir / "trainer"),
        run_name=run_name,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=3e-4,
        lr_scheduler_type="linear",
        warmup_steps=100,
        weight_decay=0.0,
        logging_strategy="steps",
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        label_names=["labels"],
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    trainer.train()
    model.config.use_cache = True
    model.eval()
    model.save_pretrained(run_dir / "adapter")
    tokenizer.save_pretrained(run_dir / "tokenizer")

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    results = evaluate_math_model(
        model, tokenizer, run_name, run_dir, trainable_parameters
    )
    print(results, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="clone pyreft, download datasets, and install it in this Python environment",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--method",
        choices=("zero_shot", "zero-shot", "lora", "loreft"),
        default="loreft",
        help="zero-shot evaluation, LoRA fine-tuning, or LoReFT fine-tuning",
    )
    parser.add_argument(
        "--component",
        choices=("block", "attn", "mlp", "both"),
        help="LoReFT component; only valid for --method loreft",
    )
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,up_proj,down_proj",
    )
    args = parser.parse_args()

    if args.prepare:
        prepare()
    elif args.method in ("zero_shot", "zero-shot"):
        if args.component is not None:
            parser.error("--component is only valid with --method loreft")
        run_zero_shot(args.model)
    elif args.method == "lora":
        if args.component is not None:
            parser.error("--component is only valid with --method loreft")
        if args.lora_rank <= 0 or args.lora_alpha <= 0:
            parser.error("--lora-rank and --lora-alpha must be positive")
        if not 0 <= args.lora_dropout < 1:
            parser.error("--lora-dropout must be in [0, 1)")
        target_modules = [
            module.strip() for module in args.lora_target_modules.split(",")
        ]
        if not target_modules or any(not module for module in target_modules):
            parser.error("--lora-target-modules must contain comma-separated names")
        run_lora(
            args.model,
            args.lora_rank,
            args.lora_alpha,
            args.lora_dropout,
            target_modules,
        )
    else:
        train(args.model, args.component or "block")


if __name__ == "__main__":
    main()
