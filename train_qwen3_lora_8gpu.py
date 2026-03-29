#!/usr/bin/env python3
import argparse
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
import torch.distributed as dist
from datasets import load_dataset, load_from_disk
from unsloth import FastLanguageModel
from unsloth.chat_templates import (
    get_chat_template,
    standardize_data_formats,
    train_on_responses_only,
)
from transformers import DataCollatorForSeq2Seq
from trl import SFTConfig, SFTTrainer


DEFAULT_DATASET_PATH = "/unsloth/conv_reb_v1_5k_qwen3_train_subset100.jsonl"
DEFAULT_OUTPUT_ROOT = "outputs/qwen3_4b_lora_8gpu_32k_subset100"
DEFAULT_RUN_NAME = "qwen3_4b_lora_8gpu_32k_subset100_torchrun_wandb"
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value is None else int(value)


def is_main_process() -> bool:
    return env_int("RANK", 0) == 0


def distributed_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def wait_for_path(path: Path, timeout_s: int = 1800, poll_s: float = 2.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if path.exists():
            return
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out waiting for {path}")


def clamp_num_proc(value: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(value, cpu_count))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="8x H200 Qwen3-4B LoRA SFT with torchrun.")
    parser.add_argument("--model-name", default="unsloth/Qwen3-4B-Instruct-2507")
    parser.add_argument("--dataset-path", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-seq-length", type=int, default=32_768)
    parser.add_argument("--preprocess-num-proc", type=int, default=4)
    parser.add_argument("--label-num-proc", type=int, default=4)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=3)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--wandb-project", default="ibragim-sft-qwen3-4b-h200-8gpu")
    parser.add_argument("--report-to", default="wandb")
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--merge-max-memory-usage", type=float, default=0.75)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--ddp-timeout-seconds", type=int, default=7200)
    parser.add_argument("--rebuild-prepared-dataset", action="store_true")
    return parser.parse_args()


def dataset_source_label(args: argparse.Namespace) -> str:
    if args.dataset_path:
        return str(Path(args.dataset_path).expanduser().resolve())
    if args.dataset_name:
        return f"{args.dataset_name}:{args.dataset_split}"
    raise ValueError("Either --dataset-path or --dataset-name must be provided.")


def load_source_dataset(args: argparse.Namespace):
    if args.dataset_path:
        dataset_path = Path(args.dataset_path).expanduser().resolve()
        dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    elif args.dataset_name:
        dataset = load_dataset(args.dataset_name, split=args.dataset_split)
    else:
        raise ValueError("Either --dataset-path or --dataset-name must be provided.")

    if args.max_samples > 0:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    if "conversations" in dataset.column_names:
        return dataset
    return standardize_data_formats(dataset)


def has_valid_labels(example) -> bool:
    return any(label != -100 for label in example["labels"])


def build_prepared_dataset(tokenizer, args: argparse.Namespace, prepared_dataset_dir: Path):
    dataset = load_source_dataset(args)
    label_masker = train_on_responses_only(
        None,
        instruction_part=INSTRUCTION_PART,
        response_part=RESPONSE_PART,
        tokenizer=tokenizer,
        return_function=True,
    )

    def tokenize_example(example):
        encoded = tokenizer.apply_chat_template(
            example["conversations"],
            tokenize=True,
            add_generation_prompt=False,
        )
        if hasattr(encoded, "data") and "input_ids" in encoded.data:
            input_ids = encoded.data["input_ids"]
            attention_mask = encoded.data.get("attention_mask")
        elif isinstance(encoded, dict):
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
        else:
            input_ids = encoded
            attention_mask = None
        if len(input_ids) > args.max_seq_length:
            input_ids = input_ids[: args.max_seq_length]
            if attention_mask is not None:
                attention_mask = attention_mask[: args.max_seq_length]

        result = {
            "input_ids": input_ids,
            "length": len(input_ids),
        }
        if attention_mask is not None:
            result["attention_mask"] = attention_mask
        return result

    dataset = dataset.map(
        tokenize_example,
        num_proc=clamp_num_proc(args.preprocess_num_proc),
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset once on rank 0",
    )
    dataset = dataset.map(
        label_masker,
        batched=True,
        num_proc=clamp_num_proc(args.label_num_proc),
        desc="Building response-only labels once on rank 0",
    )
    dataset = dataset.filter(
        has_valid_labels,
        num_proc=clamp_num_proc(args.label_num_proc),
        desc="Dropping fully masked samples once on rank 0",
    )

    prepared_dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(prepared_dataset_dir))
    return dataset


def main() -> None:
    args = parse_args()

    rank = env_int("RANK", 0)
    local_rank = env_int("LOCAL_RANK", 0)
    world_size = env_int("WORLD_SIZE", 1)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    os.environ["WANDB_PROJECT"] = args.wandb_project

    script_root = Path(__file__).resolve().parent
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = (script_root / output_root).resolve()

    prepared_dataset_dir = output_root / "prepared_dataset"
    prepared_dataset_ready = output_root / ".prepared_dataset_ready"
    trainer_output_dir = output_root / "trainer"
    lora_output_dir = output_root / "lora_adapter"
    merged_vllm_dir = output_root / "vllm_merged_16bit"

    if is_main_process():
        effective_batch = (
            args.per_device_train_batch_size
            * args.gradient_accumulation_steps
            * world_size
        )
        print(f"rank={rank} local_rank={local_rank} world_size={world_size}")
        print(f"model_name={args.model_name}")
        print(f"dataset={dataset_source_label(args)}")
        print(f"max_samples={args.max_samples}")
        print(f"max_seq_length={args.max_seq_length}")
        print(f"per_device_train_batch_size={args.per_device_train_batch_size}")
        print(f"gradient_accumulation_steps={args.gradient_accumulation_steps}")
        print(f"effective_global_batch_size={effective_batch}")
        print(f"output_root={output_root}")

    device_map = {"": f"cuda:{local_rank}"} if torch.cuda.is_available() else {"": "cpu"}

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_8bit=False,
        load_in_16bit=True,
        full_finetuning=False,
        device_map=device_map,
        use_gradient_checkpointing="unsloth",
    )

    tokenizer = get_chat_template(
        tokenizer,
        chat_template="qwen3-instruct",
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )

    if is_main_process():
        if args.rebuild_prepared_dataset and prepared_dataset_dir.exists():
            shutil.rmtree(prepared_dataset_dir)
        if args.rebuild_prepared_dataset and prepared_dataset_ready.exists():
            prepared_dataset_ready.unlink()
        if not prepared_dataset_dir.exists():
            print(f"Preparing dataset at {prepared_dataset_dir}")
            prepared_dataset = build_prepared_dataset(tokenizer, args, prepared_dataset_dir)
            print(f"Prepared dataset rows={len(prepared_dataset)}")
        prepared_dataset_ready.write_text("ready\n")
    else:
        wait_for_path(prepared_dataset_ready)

    dataset = load_from_disk(str(prepared_dataset_dir))
    if is_main_process():
        print(f"Loaded prepared dataset rows={len(dataset)}")
        if "length" in dataset.column_names and len(dataset) > 0:
            lengths = dataset["length"]
            sorted_lengths = sorted(lengths)
            print(
                "prepared_length_stats="
                f"min={sorted_lengths[0]} "
                f"median={sorted_lengths[len(sorted_lengths) // 2]} "
                f"max={sorted_lengths[-1]}"
            )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=None,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
        ),
        args=SFTConfig(
            output_dir=str(trainer_output_dir),
            dataset_text_field="text",
            max_length=args.max_seq_length,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_steps=args.warmup_steps,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            logging_steps=args.logging_steps,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
            optim="adamw_torch_fused",
            bf16=True,
            tf32=True,
            gradient_checkpointing=True,
            dataloader_num_workers=max(0, min(args.dataloader_num_workers, os.cpu_count() or 1)),
            dataloader_pin_memory=True,
            dataset_num_proc=1,
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            ddp_find_unused_parameters=False,
            ddp_timeout=args.ddp_timeout_seconds,
            weight_decay=args.weight_decay,
            lr_scheduler_type="linear",
            seed=args.seed,
            report_to=args.report_to,
            run_name=args.run_name,
        ),
    )

    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    distributed_barrier()

    save_model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    if is_main_process():
        lora_output_dir.mkdir(parents=True, exist_ok=True)
        merged_vllm_dir.mkdir(parents=True, exist_ok=True)

        save_model.save_pretrained(str(lora_output_dir))
        tokenizer.save_pretrained(str(lora_output_dir))

        save_model.save_pretrained_merged(
            str(merged_vllm_dir),
            tokenizer=tokenizer,
            save_method="merged_16bit",
            maximum_memory_usage=args.merge_max_memory_usage,
        )
        print(f"Saved LoRA adapter to {lora_output_dir}")
        print(f"Saved merged vLLM weights to {merged_vllm_dir}")
        print(train_result)

    distributed_barrier()
    cleanup_distributed()


if __name__ == "__main__":
    main()
