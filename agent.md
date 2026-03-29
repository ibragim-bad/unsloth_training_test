# Run Handoff Notes

Date: 2026-03-29 UTC
Workspace: `/unsloth`

## Goal

User wants to fine-tune `unsloth/Qwen3-4B-Instruct-2507` on an 8x H200 machine, using real multi-GPU training via `torchrun`, and save:

- LoRA adapters
- merged 16-bit weights on disk for vLLM

The user explicitly does not want 4-bit loading for training.

## Key Files

- Notebook copy for reference only:
  - `/unsloth/Qwen3_(4B)_Instruct_H200_8x_bf16.ipynb`
- Main multi-GPU training script:
  - `/unsloth/train_qwen3_lora_8gpu.py`

## What Was Learned

### 1. Notebook training was not using 8 GPUs correctly

The notebook-based run was effectively single-process:

- only one GPU was doing useful compute
- other GPUs just held small CUDA contexts
- increasing batch size based on visible GPUs caused OOM / bad assumptions

Conclusion: notebook was the wrong execution mode for real 8-GPU data parallel training.

### 2. `torchrun` did launch 8 ranks

Observed successful process topology:

- torchrun parent plus 8 worker ranks
- one main rank per GPU with ~8.6 GiB on its assigned GPU
- small NCCL/service allocations on non-primary GPUs

This indicated that `torchrun` + explicit `device_map={"": f"cuda:{LOCAL_RANK}"}` was the right direction.

### 3. First `torchrun` failure was not a model/GPU issue

Failure symptoms:

- all 8 ranks did `Formatting prompts`
- all 8 ranks also did internal TRL tokenization with `num_proc=64`
- run died with `SIGBUS` on one rank

Root cause:

- massive preprocessing oversubscription
- every rank repeated dataset preparation

### 4. Second `torchrun` failure was a synchronization bug in the script

Failure:

- non-zero ranks raised:
  - `FileNotFoundError: Directory outputs/qwen3_4b_lora_8gpu_10k/prepared_dataset not found`

Root cause:

- script tried to use `distributed_barrier()` before `torch.distributed` was initialized
- therefore ranks 1-7 did not actually wait for rank 0 to finish dataset preparation

This has been patched.

## Current State of `/unsloth/train_qwen3_lora_8gpu.py`

The script now does the following:

1. Loads model in bf16 / 16-bit, not 4-bit:
   - `load_in_4bit=False`
   - `load_in_8bit=False`
   - `load_in_16bit=True`
   - `dtype=torch.bfloat16`

2. Uses explicit rank-local device placement:
   - `device_map = {"": f"cuda:{local_rank}"}`

3. Builds LoRA model:
   - Q/K/V/O + gate/up/down targets
   - `r=32`
   - `lora_alpha=32`
   - gradient checkpointing via `"unsloth"`

4. Prepares dataset once on rank 0:
   - source dataset: `mlabonne/FineTome-100k`
   - split: `train`
   - limited to first `10_000` samples
   - converts `conversations` directly to `input_ids`
   - truncates to `max_seq_length`
   - saves prepared dataset to disk

5. Uses a filesystem-based synchronization point before `load_from_disk`:
   - prepared dataset dir:
     - `/unsloth/outputs/qwen3_4b_lora_8gpu_10k/prepared_dataset`
   - ready sentinel:
     - `/unsloth/outputs/qwen3_4b_lora_8gpu_10k/.prepared_dataset_ready`

6. Gives `SFTTrainer` an already prepared dataset:
   - `dataset_kwargs={"skip_prepare_dataset": True}`
   - `dataset_num_proc=1`

7. Still applies:
   - `train_on_responses_only(...)`

8. Saves after train:
   - LoRA adapter:
     - `/unsloth/outputs/qwen3_4b_lora_8gpu_10k/lora_adapter`
   - merged 16-bit for vLLM:
     - `/unsloth/outputs/qwen3_4b_lora_8gpu_10k/vllm_merged_16bit`

## Important Script Defaults

From the current script:

- `max_samples=10000`
- `max_seq_length=2048`
- `per_device_train_batch_size=8`
- `gradient_accumulation_steps=2`
- global batch on 8 GPUs should be `128`
- `dataloader_num_workers=1`
- `preprocess_num_proc=8`
- `max_steps=60`

## Output Directories Seen So Far

Current filesystem state:

- `/unsloth/outputs/qwen3_4b_lora_8gpu_10k` exists
- only `trainer/` was present at the time of handoff
- prepared dataset directory was missing during the previous failed run

Seen from shell:

- `/unsloth/outputs/qwen3_4b_h200_8x_bf16`
- `/unsloth/outputs/qwen3_4b_h200_8x_bf16_10k`
- `/unsloth/outputs/qwen3_4b_lora_8gpu_10k`

## Non-Training Processes Worth Knowing About

There were unrelated stale `python -` processes previously using GPU 0:

- `44440`
- `45239`

They were from separate data conversion shells, not from `torchrun`.
If they are still running in a future session, kill them before launching training.

## Recommended Next Action

Run the patched script again from a clean state:

```bash
pkill -f 'torchrun --nproc_per_node=8 /unsloth/train_qwen3_lora_8gpu.py'
torchrun --nproc_per_node=8 /unsloth/train_qwen3_lora_8gpu.py --rebuild-prepared-dataset
```

If preprocessing still looks unstable or too heavy, try the safer variant:

```bash
torchrun --nproc_per_node=8 /unsloth/train_qwen3_lora_8gpu.py \
  --rebuild-prepared-dataset \
  --preprocess-num-proc 4 \
  --dataloader-num-workers 1
```

## What To Check Immediately After Relaunch

1. Log should show rank 0 preparing dataset:

```text
Preparing dataset at /unsloth/outputs/qwen3_4b_lora_8gpu_10k/prepared_dataset
```

2. Non-zero ranks should no longer fail with `prepared_dataset not found`.

3. `nvidia-smi` should show:

- 8 training ranks
- one main allocation per GPU
- actual GPU utilization rising above 0 once training starts

4. Training should no longer show:

- repeated `Formatting prompts` from all ranks
- repeated `Tokenizing ["text"] (num_proc=64)` from all ranks

## Likely Next Debug Targets If It Still Fails

If the next run still fails, investigate in this order:

1. Whether rank 0 really writes:
   - `prepared_dataset/`
   - `.prepared_dataset_ready`

2. Whether relative vs absolute paths are still mismatched anywhere

3. Whether `build_prepared_dataset(...)` itself crashes before writing

4. Whether `train_on_responses_only(...)` on pretokenized `input_ids` behaves correctly in distributed mode

5. Whether `save_pretrained_merged(..., save_method="merged_16bit")` succeeds on rank 0 after training

## Constraints / User Intent

- user wants real 8-GPU utilization
- user wants LoRA training, not necessarily full FT
- merged vLLM-compatible output on disk is required after training
- user asked to preserve findings for handoff to the next agent

## Trajectory Data Conversion Notes

There is now a separate trajectory-to-Qwen3 conversion path for the user's JSONL data.

### Source Data

- source JSONL:
  - `/mnt/llm/home/ibragim-bad/rebench-v2-abl/train_data/conv_reb_v1_5k.jsonl`
- schema observed in source:
  - top-level keys include `instance_id`, `trajectory_id`, `conversation`
  - conversation messages use roles like:
    - `system`
    - `user`
    - `ai`
    - `tool`

### Conversion Notebook

- converter notebook:
  - `/unsloth/convert_conv_reb_v1_5k_for_unsloth.ipynb`
- converter CLI script:
  - `/unsloth/convert_trajectory_jsonl_to_qwen3.py`

Current converter behavior:

- normalizes roles to Qwen3-compatible chat messages
- maps:
  - `ai -> assistant`
  - `system_prompt -> content` for system messages
  - `text -> content` for user / assistant / tool messages
- preserves assistant `tool_calls`
- applies the `qwen3-instruct` chat template
- filters out trajectories whose rendered prompt is longer than `32k`

### Conversion Script

There is now a non-notebook entrypoint for the same conversion flow:

- `/unsloth/convert_trajectory_jsonl_to_qwen3.py`

Script behavior:

- input:
  - trajectory JSONL
- output:
  - training-ready JSONL with:
    - `instance_id`
    - `trajectory_id`
    - `conversations`
    - `rendered_token_count`
- normalization:
  - `system_prompt -> content`
  - `text -> content`
  - `ai -> assistant`
  - preserves assistant `tool_calls`
- filtering:
  - drops rows whose rendered prompt exceeds `--max-tokens`

Supported flags:

- `--input`
- `--output`
- `--model-name`
- `--chat-template`
- `--max-tokens`
- `--max-source-rows`

Example full run:

```bash
python /unsloth/convert_trajectory_jsonl_to_qwen3.py \
  --input /mnt/llm/home/ibragim-bad/rebench-v2-abl/train_data/conv_reb_v1_5k.jsonl \
  --output /unsloth/conv_reb_v1_5k_qwen3_train.jsonl \
  --max-tokens 32768
```

Example fast subset run:

```bash
python /unsloth/convert_trajectory_jsonl_to_qwen3.py \
  --input /mnt/llm/home/ibragim-bad/rebench-v2-abl/train_data/conv_reb_v1_5k.jsonl \
  --output /unsloth/conv_reb_v1_5k_qwen3_train_subset100_via_script.jsonl \
  --max-source-rows 100 \
  --max-tokens 32768
```

Observed result on the `100`-row script run:

- `100` checked
- `60` kept
- `40` dropped
- kept token lengths:
  - min: `4081`
  - median: `20747`
  - max: `32249`

### Current Fast Validation Dataset

For speed, the current converter is intentionally limited to the first `100` source rows:

- `MAX_SOURCE_ROWS = 100`
- `TARGET_MAX_TOKENS = 32_768`

Current output file:

- `/unsloth/conv_reb_v1_5k_qwen3_train_subset100.jsonl`

Observed result on the `100`-row subset:

- `100` source trajectories checked
- `60` kept
- `40` dropped for exceeding `32k`
- kept token lengths:
  - min: `4081`
  - median: `20747`
  - max: `32249`

### Training Notebook Wiring

The notebook below is already pointed at the subset trajectory dataset and configured for `32k` context:

- `/unsloth/Qwen3_(4B)_Instruct_H200_8x_bf16_my_data.ipynb`

Current notebook assumptions:

- `DATASET_PATH = "/unsloth/conv_reb_v1_5k_qwen3_train_subset100.jsonl"`
- `max_seq_length = 32_768`
- full trajectories are used as training examples
- examples longer than `32k` are expected to have been removed by the converter

### How To Expand Beyond The Fast Subset

If a future agent needs the full trajectory dataset instead of the `100`-row validation subset:

1. Edit `/unsloth/convert_conv_reb_v1_5k_for_unsloth.ipynb`
2. raise or remove `MAX_SOURCE_ROWS = 100`
3. rerun the converter notebook
4. optionally write to a full-size output filename, for example:
   - `/unsloth/conv_reb_v1_5k_qwen3_train.jsonl`
5. update `DATASET_PATH` in:
   - `/unsloth/Qwen3_(4B)_Instruct_H200_8x_bf16_my_data.ipynb`
