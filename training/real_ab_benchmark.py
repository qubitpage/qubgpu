#!/usr/bin/env python3
"""
QubGPU REAL A/B Training Benchmark
===================================

Trains Qwen2.5-Coder-1.5B on REAL workspace code with two pipelines:

  Pipeline A (Traditional): JSONL → Python tokenizer → CPU tensors → GPU
  Pipeline B (NDP Zero-Copy): .qubgpu binary → mmap → GPU tensors (no tokenizer)

Measures:
  1. Data loading throughput (samples/sec, GB/sec)
  2. Training throughput (tokens/sec, steps/sec)
  3. Loss convergence
  4. Peak GPU memory usage
  5. End-to-end wall clock time
  6. Inference quality on real coding tasks

NO synthetic data. Every training example comes from real workspace code.
"""

import os
import sys
import json
import time
import gc
import struct
import random
import traceback
from pathlib import Path

# Ensure imports work
sys.path.insert(0, "/opt/qubgpu")

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"
MAX_SEQ_LEN = 512
BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
NUM_TRAIN_STEPS = 100
LEARNING_RATE = 2e-5
WARMUP_STEPS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

REAL_JSONL = "/opt/qubgpu/datasets/real_coding_dataset.jsonl"
REAL_QUBGPU = "/opt/qubgpu/datasets/real_coding_dataset.qubgpu"
RESULTS_PATH = "/opt/qubgpu/real_benchmark_results.json"
MODEL_SAVE_A = "/opt/qubgpu/models/traditional_finetuned"
MODEL_SAVE_B = "/opt/qubgpu/models/ndp_finetuned"

# Evaluation prompts — real coding tasks from our stack
EVAL_PROMPTS = [
    {
        "prompt": "Write a PHP method for a Laravel Eloquent model that handles slug generation from the title attribute, ensuring uniqueness by appending a number if needed.",
        "category": "php_laravel",
        "expected_keywords": ["function", "slug", "Str::slug", "unique", "while", "exists"],
    },
    {
        "prompt": "Write a Python function that serializes a numpy array into a binary packet with a CRC-32 checksum, suitable for GPU transfer.",
        "category": "python_gpu",
        "expected_keywords": ["def", "numpy", "struct.pack", "crc", "bytes", "dtype"],
    },
    {
        "prompt": "Create a Medusa.js subscriber that listens to product.updated events and invalidates the storefront cache for that product.",
        "category": "medusajs",
        "expected_keywords": ["subscriber", "product.updated", "container", "resolve", "cache", "invalidate"],
    },
    {
        "prompt": "Write a Next.js server component that fetches products from an API with error handling and displays them in a responsive grid with loading states.",
        "category": "nextjs",
        "expected_keywords": ["async", "fetch", "Suspense", "grid", "loading", "error"],
    },
    {
        "prompt": "Write a Laravel Blade template for an admin dashboard page that shows a table of orders with status badges, pagination, and a search filter.",
        "category": "blade_template",
        "expected_keywords": ["@extends", "@section", "@foreach", "paginate", "search", "badge"],
    },
    {
        "prompt": "Write a ROS2 Python node that subscribes to /cmd_vel Twist messages and converts them to differential drive motor commands for a two-wheeled robot.",
        "category": "robotics",
        "expected_keywords": ["Node", "Twist", "cmd_vel", "subscriber", "wheel", "velocity"],
    },
]


# ──────────────────────────────────────────────────────────────────────
# Pipeline A: Traditional JSONL DataLoader
# ──────────────────────────────────────────────────────────────────────

class JSONLDataset(Dataset):
    """Standard JSONL dataset — tokenizes on-the-fly (traditional approach)."""

    def __init__(self, filepath, tokenizer, max_seq_length=512):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.examples = []

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        # Traditional: tokenize every access (real-world pattern)
        messages = [
            {"role": "user", "content": ex["instruction"]},
            {"role": "assistant", "content": ex["output"]},
        ]

        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        except Exception:
            text = f"{ex['instruction']}\n{ex['output']}"

        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ──────────────────────────────────────────────────────────────────────
# Pipeline B: NDP Zero-Copy DataLoader (uses existing infrastructure)
# ──────────────────────────────────────────────────────────────────────

from protocol.qubgpu import (
    KnowledgePacket, QubGPUFile, Source, Destination, PayloadType,
    PREAMBLE, HEADER_SIZE, CRC_SIZE, FILE_HEADER_SIZE, FILE_FOOTER_SIZE,
    FILE_MAGIC, crc16,
)
from training.convert import convert_jsonl_to_qubgpu
from training.dataloader import QubGPUDataset, create_dataloader


# ──────────────────────────────────────────────────────────────────────
# Benchmark Functions
# ──────────────────────────────────────────────────────────────────────

def measure_data_loading(loader, label, num_batches=50):
    """Measure pure data loading throughput."""
    print(f"\n  [{label}] Measuring data loading throughput...")

    # Warmup
    it = iter(loader)
    for _ in range(min(3, len(loader))):
        try:
            next(it)
        except StopIteration:
            break

    # Measure
    total_samples = 0
    total_tokens = 0
    start = time.perf_counter()

    it = iter(loader)
    for i in range(num_batches):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        total_samples += batch["input_ids"].shape[0]
        total_tokens += (batch["attention_mask"].sum()).item()

    elapsed = time.perf_counter() - start

    return {
        "batches": num_batches,
        "total_samples": total_samples,
        "total_tokens": int(total_tokens),
        "elapsed_sec": elapsed,
        "samples_per_sec": total_samples / elapsed,
        "tokens_per_sec": total_tokens / elapsed,
    }


def train_model(model, loader, optimizer, scheduler, num_steps, label, device):
    """Train for num_steps and record metrics."""
    print(f"\n  [{label}] Training for {num_steps} steps...")

    model.train()
    torch.cuda.reset_peak_memory_stats(device)

    losses = []
    step_times = []
    total_tokens = 0
    global_step = 0
    accum_loss = 0.0

    it = iter(loader)
    start_total = time.perf_counter()

    while global_step < num_steps:
        for accum_step in range(GRADIENT_ACCUMULATION):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            step_start = time.perf_counter()

            with torch.amp.autocast("cuda", dtype=DTYPE):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / GRADIENT_ACCUMULATION

            loss.backward()
            accum_loss += loss.item()
            total_tokens += (attention_mask.sum()).item()

        # Optimizer step
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        step_time = time.perf_counter() - step_start
        step_times.append(step_time)
        losses.append(accum_loss)
        accum_loss = 0.0
        global_step += 1

        if global_step % 20 == 0 or global_step == 1:
            print(f"    Step {global_step:>4}/{num_steps}  loss={losses[-1]:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}  "
                  f"mem={torch.cuda.max_memory_allocated(device)/1e9:.1f}GB")

    total_time = time.perf_counter() - start_total
    peak_mem = torch.cuda.max_memory_allocated(device) / (1024**3)

    return {
        "total_time_sec": total_time,
        "total_tokens": total_tokens,
        "tokens_per_sec": total_tokens / total_time,
        "steps_per_sec": num_steps / total_time,
        "avg_step_time_ms": (total_time / num_steps) * 1000,
        "peak_memory_gb": peak_mem,
        "initial_loss": losses[0] if losses else 0,
        "final_loss": losses[-1] if losses else 0,
        "loss_reduction_pct": ((losses[0] - losses[-1]) / losses[0] * 100) if losses and losses[0] > 0 else 0,
        "loss_curve": losses,
    }


def evaluate_model(model, tokenizer, prompts, label, device):
    """Generate responses for eval prompts and score quality."""
    print(f"\n  [{label}] Evaluating on {len(prompts)} coding tasks...")

    model.eval()
    results = []

    for i, task in enumerate(prompts):
        messages = [{"role": "user", "content": task["prompt"]}]

        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            text = task["prompt"] + "\n"

        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        input_ids = inputs["input_ids"].to(device)

        start = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=DTYPE):
            output_ids = model.generate(
                input_ids,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        gen_time = time.perf_counter() - start

        response = tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
        new_tokens = output_ids.shape[1] - input_ids.shape[1]

        # Score: how many expected keywords appear in the response
        keywords_found = sum(1 for kw in task["expected_keywords"]
                            if kw.lower() in response.lower())
        keyword_score = keywords_found / len(task["expected_keywords"])

        # Code quality heuristics
        has_code_block = "```" in response or "def " in response or "function " in response
        reasonable_length = 50 < len(response) < 2000
        no_repetition = len(set(response.split())) / max(len(response.split()), 1) > 0.3

        quality_score = (
            keyword_score * 0.5 +
            (1.0 if has_code_block else 0.0) * 0.25 +
            (1.0 if reasonable_length else 0.0) * 0.15 +
            (1.0 if no_repetition else 0.0) * 0.10
        )

        results.append({
            "category": task["category"],
            "prompt": task["prompt"][:100] + "...",
            "response_preview": response[:200],
            "response_length": len(response),
            "new_tokens": new_tokens,
            "gen_time_ms": gen_time * 1000,
            "tokens_per_sec": new_tokens / gen_time if gen_time > 0 else 0,
            "keyword_score": keyword_score,
            "keywords_found": keywords_found,
            "keywords_total": len(task["expected_keywords"]),
            "quality_score": quality_score,
        })

        print(f"    [{i+1}/{len(prompts)}] {task['category']:15s}  "
              f"kw={keywords_found}/{len(task['expected_keywords'])}  "
              f"quality={quality_score:.2f}  "
              f"tokens={new_tokens}  {gen_time*1000:.0f}ms")

    avg_quality = sum(r["quality_score"] for r in results) / len(results) if results else 0
    avg_keyword = sum(r["keyword_score"] for r in results) / len(results) if results else 0
    avg_tps = sum(r["tokens_per_sec"] for r in results) / len(results) if results else 0

    return {
        "tasks": results,
        "avg_quality_score": avg_quality,
        "avg_keyword_score": avg_keyword,
        "avg_tokens_per_sec": avg_tps,
    }


# ──────────────────────────────────────────────────────────────────────
# Main Benchmark
# ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("QubGPU REAL A/B Training Benchmark")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Dataset: Real workspace code (1108 examples)")
    print(f"Steps: {NUM_TRAIN_STEPS} | Batch: {BATCH_SIZE} | Grad Accum: {GRADIENT_ACCUMULATION}")
    print("=" * 70)

    # Verify CUDA
    if DEVICE == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("WARNING: Running on CPU — benchmarks will be slow")

    results = {
        "config": {
            "model": MODEL_NAME,
            "device": DEVICE,
            "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
            "max_seq_len": MAX_SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "grad_accum": GRADIENT_ACCUMULATION,
            "train_steps": NUM_TRAIN_STEPS,
            "lr": LEARNING_RATE,
            "dtype": str(DTYPE),
            "dataset_examples": 0,
        },
    }

    # ── Step 0: Verify dataset ────────────────────────────────────────
    print("\n" + "─" * 70)
    print("STEP 0: Verify real dataset")
    print("─" * 70)

    if not os.path.exists(REAL_JSONL):
        print(f"ERROR: Dataset not found at {REAL_JSONL}")
        return

    with open(REAL_JSONL) as f:
        num_examples = sum(1 for _ in f)
    jsonl_size = os.path.getsize(REAL_JSONL)
    results["config"]["dataset_examples"] = num_examples
    results["config"]["dataset_size_bytes"] = jsonl_size
    print(f"  JSONL: {num_examples} examples, {jsonl_size:,} bytes ({jsonl_size/1024:.1f} KB)")

    # ── Step 1: Convert to .qubgpu ────────────────────────────────────
    print("\n" + "─" * 70)
    print("STEP 1: Convert JSONL → .qubgpu (NDP binary format)")
    print("─" * 70)

    convert_start = time.perf_counter()
    convert_stats = convert_jsonl_to_qubgpu(
        input_path=REAL_JSONL,
        output_path=REAL_QUBGPU,
        tokenizer_name=MODEL_NAME,
        max_tokens_per_packet=256,
        system_prompt="You are a senior full-stack developer specializing in Laravel PHP, Medusa.js, Next.js, Python GPU programming, and robotics.",
        chat_template=True,
    )
    convert_time = time.perf_counter() - convert_start
    results["conversion"] = {**convert_stats, "wall_clock_sec": convert_time}

    qubgpu_size = os.path.getsize(REAL_QUBGPU)
    print(f"  .qubgpu created: {qubgpu_size:,} bytes ({qubgpu_size/1024:.1f} KB)")
    print(f"  Conversion time: {convert_time:.2f}s")

    # ── Step 2: Load model and tokenizer ──────────────────────────────
    print("\n" + "─" * 70)
    print("STEP 2: Load model and tokenizer")
    print("─" * 70)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"  Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  Loading model: {MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=DTYPE,
        device_map="auto",
        trust_remote_code=True,
    )

    param_count = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {param_count:,} ({trainable:,} trainable)")
    print(f"  GPU memory after load: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Enable gradient checkpointing to save memory
    model.gradient_checkpointing_enable()

    results["model"] = {
        "name": MODEL_NAME,
        "parameters": param_count,
        "trainable": trainable,
        "gpu_mem_after_load_gb": torch.cuda.memory_allocated() / 1e9,
    }

    # ── Step 3: Evaluate BASE model (before any training) ─────────────
    print("\n" + "─" * 70)
    print("STEP 3: Evaluate BASE model (no fine-tuning)")
    print("─" * 70)

    base_eval = evaluate_model(model, tokenizer, EVAL_PROMPTS, "BASE", DEVICE)
    results["eval_base"] = base_eval
    print(f"\n  BASE avg quality: {base_eval['avg_quality_score']:.3f}")
    print(f"  BASE avg keyword: {base_eval['avg_keyword_score']:.3f}")

    # ══════════════════════════════════════════════════════════════════
    # PIPELINE A: Traditional JSONL Training
    # ══════════════════════════════════════════════════════════════════

    print("\n" + "═" * 70)
    print("PIPELINE A: Traditional JSONL → Tokenizer → GPU")
    print("═" * 70)

    # Reload model fresh for fair comparison
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model_a = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=DTYPE,
        device_map="auto",
        trust_remote_code=True,
    )
    model_a.gradient_checkpointing_enable()

    # Create traditional dataloader
    print("\n  Creating JSONL DataLoader...")
    jsonl_ds_start = time.perf_counter()
    jsonl_dataset = JSONLDataset(REAL_JSONL, tokenizer, max_seq_length=MAX_SEQ_LEN)
    jsonl_ds_time = time.perf_counter() - jsonl_ds_start
    jsonl_loader = DataLoader(
        jsonl_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    print(f"  JSONL dataset init: {jsonl_ds_time:.3f}s ({len(jsonl_dataset)} examples)")

    # Measure data loading
    data_load_a = measure_data_loading(jsonl_loader, "A-JSONL", num_batches=50)
    results["data_loading_a"] = {**data_load_a, "init_time_sec": jsonl_ds_time}
    print(f"  Data loading: {data_load_a['samples_per_sec']:.1f} samples/sec, "
          f"{data_load_a['tokens_per_sec']:.0f} tokens/sec")

    # Train
    optimizer_a = torch.optim.AdamW(model_a.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler_a = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_a, NUM_TRAIN_STEPS)

    train_a = train_model(model_a, jsonl_loader, optimizer_a, scheduler_a,
                          NUM_TRAIN_STEPS, "A-TRADITIONAL", DEVICE)
    results["training_a"] = train_a

    print(f"\n  Pipeline A Training Complete:")
    print(f"    Time:         {train_a['total_time_sec']:.1f}s")
    print(f"    Throughput:   {train_a['tokens_per_sec']:.0f} tokens/sec")
    print(f"    Loss:         {train_a['initial_loss']:.4f} → {train_a['final_loss']:.4f} "
          f"({train_a['loss_reduction_pct']:.1f}% ↓)")
    print(f"    Peak Memory:  {train_a['peak_memory_gb']:.2f} GB")

    # Evaluate after training
    eval_a = evaluate_model(model_a, tokenizer, EVAL_PROMPTS, "A-TRAINED", DEVICE)
    results["eval_a"] = eval_a
    print(f"\n  Pipeline A Quality: {eval_a['avg_quality_score']:.3f} "
          f"(base was {base_eval['avg_quality_score']:.3f})")

    # Save model A
    print(f"  Saving model A to {MODEL_SAVE_A}")
    os.makedirs(MODEL_SAVE_A, exist_ok=True)
    model_a.save_pretrained(MODEL_SAVE_A)
    tokenizer.save_pretrained(MODEL_SAVE_A)

    del model_a, optimizer_a, scheduler_a, jsonl_loader, jsonl_dataset
    gc.collect()
    torch.cuda.empty_cache()

    # ══════════════════════════════════════════════════════════════════
    # PIPELINE B: NDP Zero-Copy Binary Training
    # ══════════════════════════════════════════════════════════════════

    print("\n" + "═" * 70)
    print("PIPELINE B: NDP Zero-Copy (.qubgpu mmap → GPU)")
    print("═" * 70)

    model_b = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=DTYPE,
        device_map="auto",
        trust_remote_code=True,
    )
    model_b.gradient_checkpointing_enable()

    # Create NDP dataloader
    print("\n  Creating NDP DataLoader (memory-mapped)...")
    ndp_ds_start = time.perf_counter()
    ndp_loader, ndp_dataset = create_dataloader(
        filepath=REAL_QUBGPU,
        batch_size=BATCH_SIZE,
        max_seq_length=MAX_SEQ_LEN,
        pad_token_id=tokenizer.pad_token_id or 0,
        crc_drop_rate=0.0,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    ndp_ds_time = time.perf_counter() - ndp_ds_start
    print(f"  NDP dataset init: {ndp_ds_time:.3f}s ({len(ndp_dataset)} groups, "
          f"{ndp_dataset.stats['total_packets']} packets)")

    # Measure data loading
    data_load_b = measure_data_loading(ndp_loader, "B-NDP", num_batches=50)
    results["data_loading_b"] = {
        **data_load_b,
        "init_time_sec": ndp_ds_time,
        "file_size_mb": ndp_dataset.stats["file_size_mb"],
    }
    print(f"  Data loading: {data_load_b['samples_per_sec']:.1f} samples/sec, "
          f"{data_load_b['tokens_per_sec']:.0f} tokens/sec")

    # Train
    optimizer_b = torch.optim.AdamW(model_b.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler_b = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_b, NUM_TRAIN_STEPS)

    train_b = train_model(model_b, ndp_loader, optimizer_b, scheduler_b,
                          NUM_TRAIN_STEPS, "B-NDP-ZEROCOPY", DEVICE)
    results["training_b"] = train_b

    print(f"\n  Pipeline B Training Complete:")
    print(f"    Time:         {train_b['total_time_sec']:.1f}s")
    print(f"    Throughput:   {train_b['tokens_per_sec']:.0f} tokens/sec")
    print(f"    Loss:         {train_b['initial_loss']:.4f} → {train_b['final_loss']:.4f} "
          f"({train_b['loss_reduction_pct']:.1f}% ↓)")
    print(f"    Peak Memory:  {train_b['peak_memory_gb']:.2f} GB")

    # Evaluate after training
    eval_b = evaluate_model(model_b, tokenizer, EVAL_PROMPTS, "B-TRAINED", DEVICE)
    results["eval_b"] = eval_b
    print(f"\n  Pipeline B Quality: {eval_b['avg_quality_score']:.3f} "
          f"(base was {base_eval['avg_quality_score']:.3f})")

    # Save model B
    print(f"  Saving model B to {MODEL_SAVE_B}")
    os.makedirs(MODEL_SAVE_B, exist_ok=True)
    model_b.save_pretrained(MODEL_SAVE_B)
    tokenizer.save_pretrained(MODEL_SAVE_B)

    # ══════════════════════════════════════════════════════════════════
    # PIPELINE B+: NDP with CRC-Drop Robustness Test
    # ══════════════════════════════════════════════════════════════════

    print("\n" + "═" * 70)
    print("PIPELINE B+: NDP with 5% CRC-Drop (robustness test)")
    print("═" * 70)

    del model_b, optimizer_b, scheduler_b, ndp_loader, ndp_dataset
    gc.collect()
    torch.cuda.empty_cache()

    model_b2 = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=DTYPE,
        device_map="auto",
        trust_remote_code=True,
    )
    model_b2.gradient_checkpointing_enable()

    ndp_loader_crc, ndp_dataset_crc = create_dataloader(
        filepath=REAL_QUBGPU,
        batch_size=BATCH_SIZE,
        max_seq_length=MAX_SEQ_LEN,
        pad_token_id=tokenizer.pad_token_id or 0,
        crc_drop_rate=0.05,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    optimizer_b2 = torch.optim.AdamW(model_b2.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler_b2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_b2, NUM_TRAIN_STEPS)

    train_b2 = train_model(model_b2, ndp_loader_crc, optimizer_b2, scheduler_b2,
                           NUM_TRAIN_STEPS, "B+-CRC-DROP", DEVICE)
    results["training_b_crc"] = train_b2

    eval_b2 = evaluate_model(model_b2, tokenizer, EVAL_PROMPTS, "B+-CRC-DROP", DEVICE)
    results["eval_b_crc"] = eval_b2
    print(f"\n  Pipeline B+ Quality: {eval_b2['avg_quality_score']:.3f}")

    del model_b2, optimizer_b2, scheduler_b2, ndp_loader_crc, ndp_dataset_crc
    gc.collect()
    torch.cuda.empty_cache()

    # ══════════════════════════════════════════════════════════════════
    # FINAL COMPARISON
    # ══════════════════════════════════════════════════════════════════

    print("\n" + "═" * 70)
    print("FINAL RESULTS: REAL A/B Benchmark Comparison")
    print("═" * 70)

    # Data loading comparison
    dl_speedup = data_load_b["samples_per_sec"] / max(data_load_a["samples_per_sec"], 0.001)
    tok_speedup = data_load_b["tokens_per_sec"] / max(data_load_a["tokens_per_sec"], 0.001)

    print(f"\n  DATA LOADING:")
    print(f"    {'Metric':<30s} {'Traditional':>15s} {'NDP Zero-Copy':>15s} {'Speedup':>10s}")
    print(f"    {'─'*70}")
    print(f"    {'Init time (sec)':<30s} {jsonl_ds_time:>15.3f} {ndp_ds_time:>15.3f} {jsonl_ds_time/max(ndp_ds_time,0.001):>9.1f}x")
    print(f"    {'Samples/sec':<30s} {data_load_a['samples_per_sec']:>15.1f} {data_load_b['samples_per_sec']:>15.1f} {dl_speedup:>9.1f}x")
    print(f"    {'Tokens/sec':<30s} {data_load_a['tokens_per_sec']:>15.0f} {data_load_b['tokens_per_sec']:>15.0f} {tok_speedup:>9.1f}x")

    # Storage comparison
    print(f"\n  STORAGE:")
    print(f"    {'JSONL size':<30s} {jsonl_size:>15,} bytes")
    print(f"    {'.qubgpu size':<30s} {qubgpu_size:>15,} bytes")
    print(f"    {'Ratio':<30s} {qubgpu_size/jsonl_size:>14.2f}x")

    # Training comparison
    train_speedup = train_b["tokens_per_sec"] / max(train_a["tokens_per_sec"], 0.001)
    step_speedup = train_b["steps_per_sec"] / max(train_a["steps_per_sec"], 0.001)

    print(f"\n  TRAINING:")
    print(f"    {'Metric':<30s} {'Traditional':>15s} {'NDP Zero-Copy':>15s} {'Speedup':>10s}")
    print(f"    {'─'*70}")
    print(f"    {'Total time (sec)':<30s} {train_a['total_time_sec']:>15.1f} {train_b['total_time_sec']:>15.1f} {train_a['total_time_sec']/max(train_b['total_time_sec'],0.001):>9.1f}x")
    print(f"    {'Tokens/sec':<30s} {train_a['tokens_per_sec']:>15.0f} {train_b['tokens_per_sec']:>15.0f} {train_speedup:>9.1f}x")
    print(f"    {'Steps/sec':<30s} {train_a['steps_per_sec']:>15.2f} {train_b['steps_per_sec']:>15.2f} {step_speedup:>9.1f}x")
    print(f"    {'Avg step (ms)':<30s} {train_a['avg_step_time_ms']:>15.1f} {train_b['avg_step_time_ms']:>15.1f}")
    print(f"    {'Peak memory (GB)':<30s} {train_a['peak_memory_gb']:>15.2f} {train_b['peak_memory_gb']:>15.2f}")
    print(f"    {'Initial loss':<30s} {train_a['initial_loss']:>15.4f} {train_b['initial_loss']:>15.4f}")
    print(f"    {'Final loss':<30s} {train_a['final_loss']:>15.4f} {train_b['final_loss']:>15.4f}")
    print(f"    {'Loss reduction %':<30s} {train_a['loss_reduction_pct']:>14.1f}% {train_b['loss_reduction_pct']:>14.1f}%")

    # Quality comparison
    print(f"\n  MODEL QUALITY (6 real coding tasks):")
    print(f"    {'Metric':<30s} {'Base':>10s} {'Traditional':>15s} {'NDP':>15s} {'NDP+CRC':>10s}")
    print(f"    {'─'*80}")
    print(f"    {'Quality score':<30s} {base_eval['avg_quality_score']:>10.3f} {eval_a['avg_quality_score']:>15.3f} {eval_b['avg_quality_score']:>15.3f} {eval_b2['avg_quality_score']:>10.3f}")
    print(f"    {'Keyword score':<30s} {base_eval['avg_keyword_score']:>10.3f} {eval_a['avg_keyword_score']:>15.3f} {eval_b['avg_keyword_score']:>15.3f} {eval_b2['avg_keyword_score']:>10.3f}")
    print(f"    {'Avg tokens/sec':<30s} {base_eval['avg_tokens_per_sec']:>10.1f} {eval_a['avg_tokens_per_sec']:>15.1f} {eval_b['avg_tokens_per_sec']:>15.1f} {eval_b2['avg_tokens_per_sec']:>10.1f}")

    # Summary
    results["summary"] = {
        "data_loading_speedup": dl_speedup,
        "token_loading_speedup": tok_speedup,
        "training_speedup": train_speedup,
        "training_time_saved_sec": train_a["total_time_sec"] - train_b["total_time_sec"],
        "storage_ratio": qubgpu_size / jsonl_size,
        "quality_base": base_eval["avg_quality_score"],
        "quality_traditional": eval_a["avg_quality_score"],
        "quality_ndp": eval_b["avg_quality_score"],
        "quality_ndp_crc_drop": eval_b2["avg_quality_score"],
        "quality_improvement_a": eval_a["avg_quality_score"] - base_eval["avg_quality_score"],
        "quality_improvement_b": eval_b["avg_quality_score"] - base_eval["avg_quality_score"],
    }

    verdict = "NDP" if train_b["tokens_per_sec"] > train_a["tokens_per_sec"] else "Traditional"
    print(f"\n  VERDICT: {verdict} pipeline is faster for training")
    print(f"  Data loading: NDP is {dl_speedup:.1f}x {'faster' if dl_speedup > 1 else 'slower'}")
    print(f"  Training throughput: NDP is {train_speedup:.1f}x {'faster' if train_speedup > 1 else 'slower'}")
    print(f"  Quality delta: {results['summary']['quality_improvement_b'] - results['summary']['quality_improvement_a']:+.3f}")

    # Save results
    # Remove loss_curve for JSON serialization (too large)
    for key in ["training_a", "training_b", "training_b_crc"]:
        if key in results and "loss_curve" in results[key]:
            results[key]["loss_curve_sample"] = results[key]["loss_curve"][::10]  # Every 10th
            del results[key]["loss_curve"]

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {RESULTS_PATH}")

    print("\n" + "═" * 70)
    print("BENCHMARK COMPLETE")
    print("═" * 70)

    return results


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        traceback.print_exc()
        sys.exit(1)
