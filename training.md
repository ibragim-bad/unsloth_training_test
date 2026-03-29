# Training Handoff

Date: 2026-03-29 UTC
Workspace: `/unsloth`

## Goal

Довести до рабочего состояния реальный multi-GPU LoRA fine-tuning `unsloth/Qwen3-4B-Instruct-2507` через `torchrun` на 8x H200, без `load_in_4bit`, с сохранением:

- LoRA adapters
- merged 16-bit weights на диск в формате для vLLM

## Main Files

- Context / handoff: `/unsloth/agent.md`
- Current training script: `/unsloth/train_qwen3_lora_8gpu.py`
- Current full dataset: `/unsloth/conv_reb_v1_5k_qwen3_train.jsonl`
- Small validation dataset: `/unsloth/conv_reb_v1_5k_qwen3_train_subset100.jsonl`
- Active run log: `/unsloth/logs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k_torchrun_wandb.log`

## What Was Fixed In `train_qwen3_lora_8gpu.py`

Скрипт уже существенно исправлен и сейчас отличается от исходного состояния.

### 1. Реальный multi-process запуск

- используется `torchrun`
- device placement привязан к `LOCAL_RANK`
- `device_map = {"": f"cuda:{local_rank}"}`

### 2. LoRA / bf16 / no 4-bit

- `load_in_4bit=False`
- `load_in_8bit=False`
- `load_in_16bit=True`
- `dtype=torch.bfloat16`

### 3. Контекст 32k

- `max_seq_length=32768`

### 4. Dataset preparation only once on rank 0

Скрипт теперь:

- готовит dataset только на rank 0
- сохраняет prepared dataset в output dir
- пишет sentinel `.prepared_dataset_ready`
- остальные rank ждут появления sentinel и только потом делают `load_from_disk(...)`

### 5. Исправлен краш на local JSONL dataset

Раньше `standardize_data_formats(dataset)` падал на локальном JSONL с полем `conversations`.

Исправление:

- если в dataset уже есть `conversations`, стандартализация пропускается

### 6. Исправлен баг токенизации

Раньше `tokenizer.apply_chat_template(..., tokenize=True)` возвращал `BatchEncoding`, и этот объект ошибочно складывался в `input_ids`, из-за чего позже ломался `train_on_responses_only`.

Исправление:

- из `BatchEncoding` явно достаются `input_ids` и `attention_mask`

### 7. Response-only labels считаются заранее

Чтобы TRL/Unsloth не пытался заново готовить dataset на каждом ранке:

- `train_on_responses_only(..., return_function=True)` используется на rank 0
- labels строятся заранее и сохраняются в prepared dataset
- trainer получает уже готовый dataset с `skip_prepare_dataset=True`

### 8. Финальное сохранение артефактов

На rank 0 после `train()` скрипт должен сохранять:

- `<output_root>/lora_adapter`
- `<output_root>/vllm_merged_16bit`

## Current Script Defaults

На момент handoff в `/unsloth/train_qwen3_lora_8gpu.py` важны такие defaults:

- default dataset path: `/unsloth/conv_reb_v1_5k_qwen3_train_subset100.jsonl`
- default output root: `outputs/qwen3_4b_lora_8gpu_32k_subset100`
- default run name: `qwen3_4b_lora_8gpu_32k_subset100_torchrun_wandb`
- default W&B project: `ibragim-sft-qwen3-4b-h200-8gpu`
- `max_seq_length=32768`
- `per_device_train_batch_size=1`
- `gradient_accumulation_steps=8`
- `preprocess_num_proc=4`
- `label_num_proc=4`
- `dataloader_num_workers=0`
- default `max_steps=6`
- default `save_steps=3`

## Proven Working Cases

### 1. 1-GPU subset100 sanity run succeeded end-to-end

На маленьком subset run:

- prepared dataset был собран
- train step прошёл
- LoRA adapter сохранился
- merged 16-bit сохранился

### 2. 8-GPU subset100 torchrun succeeded end-to-end

Проверочный запуск на 8 GPU тоже уже проходил полностью.

Подтверждено:

- `world_size=8`
- `Data Parallel GPUs = 8`
- train loop стартовал
- LoRA adapter сохранялся
- merged 16-bit сохранялся

То есть базовая архитектура скрипта уже рабочая именно в multi-GPU режиме.

## Output Cleanup Already Done

По запросу пользователя из `/unsloth/outputs` были удалены старые / ненужные прогоны, включая:

- `qwen3_4b_h200_8x_bf16`
- `qwen3_4b_h200_8x_bf16_10k`
- `qwen3_4b_h200_8x_bf16_conv_reb_32k`
- `qwen3_4b_lora_8gpu_10k`
- `qwen3_4b_lora_8gpu_32k_subset100`
- `qwen3_4b_lora_8gpu_32k_subset100_exitcheck`
- старый `qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k` перед новым запуском

## Current Active Full-Dataset Run

На момент handoff активен detached full run:

- parent PID: `121192`
- command:

```bash
/unsloth/unsloth_env/bin/python3 /unsloth/unsloth_env/bin/torchrun \
  --standalone \
  --nproc_per_node=8 \
  /unsloth/train_qwen3_lora_8gpu.py \
  --dataset-path /unsloth/conv_reb_v1_5k_qwen3_train.jsonl \
  --output-root outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k \
  --run-name qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k_torchrun_wandb \
  --rebuild-prepared-dataset \
  --max-steps 60 \
  --save-steps 10
```

At `2026-03-29 13:49:09 UTC`:

- PID `121192` was alive
- PPID = `1`
- elapsed ~ `02:24`

## Current Log State

Log file:

- `/unsloth/logs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k_torchrun_wandb.log`

Что уже точно видно в логе:

1. run стартовал на 8 rank
2. model weights загрузились
3. full dataset loaded from `/unsloth/conv_reb_v1_5k_qwen3_train.jsonl`
4. dataset size:
   - `2987` examples
5. dataset подготовлен один раз на rank 0
6. labels построены
7. prepared dataset сохранён на диск
8. prepared dataset успешно загружен
9. Unsloth видит `Data Parallel GPUs = 8`
10. W&B run инициализирован:
   - project: `ibragim-sft-qwen3-4b-h200-8gpu`
   - run: `qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k_torchrun_wandb`
   - W&B run id: `xctwhn88`

Ключевые строки из лога:

- `Prepared dataset rows=2987`
- `Loaded prepared dataset rows=2987`
- `prepared_length_stats=min=3281 median=21812 max=32759`
- `Data Parallel GPUs = 8`
- `Total batch size (1 x 8 x 8) = 64`
- progress bar entered: `0/60`

Последняя видимая стадия в логе:

- `trainer.train()` уже начался
- после этого в лог попали строки `Unsloth: Will smartly offload gradients to save VRAM!`

## Important Observation Right Before Handoff

Хотя log на момент handoff не продвинулся дальше `0/60`, GPU telemetry показывает, что процессы реально выполняют compute на всех 8 GPU.

Проверено через `nvidia-smi pmon -c 1`:

- GPU0: PID `121293` SM ~ `98%`
- GPU1: PID `121294` SM ~ `95%`
- GPU3: PID `121296` SM ~ `85%`
- GPU4: PID `121297` SM ~ `85%`
- GPU5: PID `121298` SM ~ `75%`
- GPU6: PID `121299` SM ~ `87%`
- GPU7: PID `121300` SM ~ `95%`

Это выглядит как реальный compute на rank-local GPU, а не как idle/wait.

Дополнительно видно процессы `torch._inductor.compile_worker`, поэтому вероятнее всего ран находится в фазе первого compile / warmup вокруг первого train step, а не в deadlock на dataset prep.

## Current Files In Output Root

На момент handoff в output root уже есть:

- `/unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k/.prepared_dataset_ready`
- `/unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k/prepared_dataset/data-00000-of-00002.arrow`
- `/unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k/prepared_dataset/data-00001-of-00002.arrow`
- `/unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k/prepared_dataset/dataset_info.json`
- `/unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k/prepared_dataset/state.json`

Финальных артефактов пока ещё не было видно:

- `/unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k/lora_adapter`
- `/unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k/vllm_merged_16bit`

Их нужно проверить после завершения run.

## What Next Agent Should Do First

### 1. Do not kill the current run immediately

Сначала проверить, не вышел ли он из compile/warmup в реальные шаги.

### 2. First commands to run

```bash
tail -n 200 /unsloth/logs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k_torchrun_wandb.log
```

```bash
nvidia-smi
```

```bash
nvidia-smi pmon -c 1
```

```bash
ps -p 121192 -o pid,ppid,etime,%cpu,%mem,cmd
```

```bash
find /unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k -maxdepth 2 -type f | sort
```

### 3. If the run finishes successfully

Проверить наличие:

- `/unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k/lora_adapter`
- `/unsloth/outputs/qwen3_4b_lora_8gpu_32k_conv_reb_v1_5k/vllm_merged_16bit`

и убедиться, что merged 16-bit пригоден для vLLM по структуре файлов.

### 4. If the run stalls for too long

Локализовать причину уже после точки входа в train loop:

- compile / inductor warmup
- deadlock в distributed backward
- issue в first batch
- hanging checkpoint save

### 5. If restart is needed

Использовать тот же script и тот же full dataset, не откатывая уже внесённые исправления.

## High-Signal Summary

Главное на момент handoff:

- `train_qwen3_lora_8gpu.py` уже исправлен под реальный 8-GPU `torchrun`
- dataset prep race и JSONL preprocessing bug уже устранены
- 8-GPU subset run уже был успешно доведён до train + save
- полный run на `/unsloth/conv_reb_v1_5k_qwen3_train.jsonl` сейчас активен
- prepared dataset собран и загружен
- W&B инициализирован
- 8 GPU показывают реальный compute
- осталось дождаться продвижения train steps либо чётко локализовать, если зависание происходит уже после входа в train loop
