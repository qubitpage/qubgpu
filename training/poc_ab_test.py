#!/usr/bin/env python3
"""
QubGPU Proof-of-Concept: A/B Training Test

Compares:
  Run A: Standard JSONL DataLoader (baseline)
  Run B: QubGPU NDP DataLoader (protocol)
  Run C: QubGPU NDP with 5% CRC-Drop (robustness)

Uses a small synthetic coding dataset + Qwen2.5-Coder-1.5B (fits easily on RTX 3090).
Measures: data loading time, training throughput, loss convergence.
"""

import os
import sys
import json
import time
import struct
import random
import gc

sys.path.insert(0, "/opt/qubgpu")

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from protocol.qubgpu import (
    KnowledgePacket,
    QubGPUFile,
    Source,
    Destination,
    PayloadType,
    crc16,
)
from training.convert import tokens_to_payload, payload_to_tokens
from training.dataloader import QubGPUDataset, create_dataloader


# ──────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"
DATASET_SIZE = 2000       # Number of training examples
MAX_SEQ_LEN = 512         # Max sequence length
BATCH_SIZE = 4
NUM_TRAIN_STEPS = 200     # Steps per run
LEARNING_RATE = 2e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

JSONL_PATH = "/opt/qubgpu/datasets/poc_dataset.jsonl"
QUBGPU_PATH = "/opt/qubgpu/datasets/poc_dataset.qubgpu"
RESULTS_PATH = "/opt/qubgpu/results.json"


# ──────────────────────────────────────────────────────────────────────
# Step 1: Generate synthetic coding dataset
# ──────────────────────────────────────────────────────────────────────

def generate_dataset():
    """Generate a synthetic coding instruction dataset."""
    print(f"\n{'='*60}")
    print("Step 1: Generating synthetic coding dataset")
    print(f"{'='*60}")

    templates = [
        {
            "instruction": "Write a Python function to calculate the {op} of a list of numbers.",
            "output": "def calc_{op}(numbers):\n    if not numbers:\n        return 0\n    return {impl}\n\n# Example\nresult = calc_{op}([1, 2, 3, 4, 5])\nprint(f'Result: {{result}}')",
            "vars": [
                {"op": "sum", "impl": "sum(numbers)"},
                {"op": "average", "impl": "sum(numbers) / len(numbers)"},
                {"op": "maximum", "impl": "max(numbers)"},
                {"op": "minimum", "impl": "min(numbers)"},
                {"op": "product", "impl": "1\n    for n in numbers:\n        result *= n\n    return result"},
            ],
        },
        {
            "instruction": "Create a Python class called {name} with {attrs}.",
            "output": "class {name}:\n    def __init__(self, {init_args}):\n{init_body}\n\n    def __repr__(self):\n        return f'{name}({repr_args})'\n\n    def to_dict(self):\n        return {{{dict_items}}}",
            "vars": [
                {"name": "User", "attrs": "name and email attributes", "init_args": "name: str, email: str", "init_body": "        self.name = name\n        self.email = email", "repr_args": "{self.name}, {self.email}", "dict_items": "'name': self.name, 'email': self.email"},
                {"name": "Product", "attrs": "title, price, and stock attributes", "init_args": "title: str, price: float, stock: int = 0", "init_body": "        self.title = title\n        self.price = price\n        self.stock = stock", "repr_args": "{self.title}, ${self.price}", "dict_items": "'title': self.title, 'price': self.price, 'stock': self.stock"},
                {"name": "Vector", "attrs": "x and y coordinates", "init_args": "x: float = 0, y: float = 0", "init_body": "        self.x = x\n        self.y = y", "repr_args": "{self.x}, {self.y}", "dict_items": "'x': self.x, 'y': self.y"},
            ],
        },
        {
            "instruction": "Write a function to {task} in Python.",
            "output": "def {func_name}({args}):\n    \"\"\"Function to {task}.\"\"\"\n{body}\n\n# Test\n{test}",
            "vars": [
                {"task": "check if a string is a palindrome", "func_name": "is_palindrome", "args": "s: str", "body": "    cleaned = s.lower().replace(' ', '')\n    return cleaned == cleaned[::-1]", "test": "print(is_palindrome('racecar'))  # True"},
                {"task": "find the factorial of a number", "func_name": "factorial", "args": "n: int", "body": "    if n <= 1:\n        return 1\n    return n * factorial(n - 1)", "test": "print(factorial(5))  # 120"},
                {"task": "reverse a linked list", "func_name": "reverse_list", "args": "head", "body": "    prev = None\n    current = head\n    while current:\n        next_node = current.next\n        current.next = prev\n        prev = current\n        current = next_node\n    return prev", "test": "# Requires ListNode class"},
                {"task": "merge two sorted arrays", "func_name": "merge_sorted", "args": "a: list, b: list", "body": "    result = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            result.append(a[i])\n            i += 1\n        else:\n            result.append(b[j])\n            j += 1\n    result.extend(a[i:])\n    result.extend(b[j:])\n    return result", "test": "print(merge_sorted([1,3,5], [2,4,6]))"},
                {"task": "flatten a nested list", "func_name": "flatten", "args": "lst: list", "body": "    result = []\n    for item in lst:\n        if isinstance(item, list):\n            result.extend(flatten(item))\n        else:\n            result.append(item)\n    return result", "test": "print(flatten([1, [2, [3, 4]], 5]))  # [1,2,3,4,5]"},
            ],
        },
        {
            "instruction": "Explain the concept of {concept} in programming and give an example.",
            "output": "{concept} is {explanation}\n\nExample in Python:\n```python\n{code}\n```\n\nKey points:\n{points}",
            "vars": [
                {"concept": "recursion", "explanation": "a technique where a function calls itself to solve smaller subproblems.", "code": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)", "points": "- Must have a base case\n- Each recursive call should approach the base case\n- Uses the call stack for state"},
                {"concept": "closures", "explanation": "an inner function that captures variables from its enclosing scope.", "code": "def make_counter():\n    count = 0\n    def increment():\n        nonlocal count\n        count += 1\n        return count\n    return increment\n\nc = make_counter()\nprint(c(), c(), c())  # 1 2 3", "points": "- Inner function remembers enclosing scope\n- Used for data encapsulation\n- Common in decorators and callbacks"},
                {"concept": "generators", "explanation": "a special type of function that yields values lazily, one at a time.", "code": "def fibonacci_gen(limit):\n    a, b = 0, 1\n    while a < limit:\n        yield a\n        a, b = b, a + b\n\nfor num in fibonacci_gen(100):\n    print(num)", "points": "- Use yield instead of return\n- Memory efficient for large sequences\n- Can be infinite"},
            ],
        },
    ]

    examples = []
    for i in range(DATASET_SIZE):
        template = random.choice(templates)
        var_set = random.choice(template["vars"])
        instruction = template["instruction"].format(**var_set)
        output = template["output"].format(**var_set)
        examples.append({
            "instruction": instruction,
            "output": output,
            "category": "code",
        })

    os.makedirs(os.path.dirname(JSONL_PATH), exist_ok=True)
    with open(JSONL_PATH, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"  Generated {len(examples)} examples → {JSONL_PATH}")
    print(f"  File size: {os.path.getsize(JSONL_PATH):,} bytes")
    return examples


# ──────────────────────────────────────────────────────────────────────
# Step 2: Convert JSONL → .qubgpu
# ──────────────────────────────────────────────────────────────────────

def convert_to_qubgpu(tokenizer):
    """Convert JSONL to .qubgpu using the protocol."""
    print(f"\n{'='*60}")
    print("Step 2: Converting JSONL → .qubgpu (NDP Knowledge Packets)")
    print(f"{'='*60}")

    start = time.perf_counter()

    # Read JSONL
    examples = []
    with open(JSONL_PATH) as f:
        for line in f:
            examples.append(json.loads(line))

    # Convert to packets
    packets = []
    for i, ex in enumerate(examples):
        group_id = random.getrandbits(16)

        # Tokenize using chat template
        messages = [
            {"role": "user", "content": ex["instruction"]},
            {"role": "assistant", "content": ex["output"]},
        ]
        try:
            token_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
        except Exception:
            text = ex["instruction"] + "\n" + ex["output"]
            token_ids = tokenizer.encode(text)

        # Split into 256-token packets
        max_per_pkt = 256
        for seq_num, start_idx in enumerate(range(0, len(token_ids), max_per_pkt)):
            chunk = token_ids[start_idx:start_idx + max_per_pkt]
            payload = tokens_to_payload(group_id, seq_num, chunk)
            packets.append(KnowledgePacket(
                source=Source.CODE_REPO,
                destination=Destination.BROADCAST,
                type_id=PayloadType.TOKEN_IDS,
                payload=payload,
            ))

    # Write .qubgpu file
    total_bytes = QubGPUFile.write(QUBGPU_PATH, packets, dataset_name="poc_coding")
    elapsed = time.perf_counter() - start

    jsonl_size = os.path.getsize(JSONL_PATH)
    print(f"  Packets created: {len(packets):,}")
    print(f"  JSONL size:      {jsonl_size:,} bytes")
    print(f"  .qubgpu size:    {total_bytes:,} bytes")
    print(f"  Ratio:           {total_bytes/jsonl_size:.2f}x")
    print(f"  Conversion time: {elapsed:.3f}s")
    print(f"  Throughput:      {len(packets)/elapsed:,.0f} packets/sec")

    return packets


# ──────────────────────────────────────────────────────────────────────
# Standard JSONL Dataset (baseline)
# ──────────────────────────────────────────────────────────────────────

class JSONLDataset(Dataset):
    """Standard JSONL-based dataset that tokenizes on-the-fly."""

    def __init__(self, jsonl_path, tokenizer, max_seq_length=512):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.examples = []
        with open(jsonl_path) as f:
            for line in f:
                self.examples.append(json.loads(line))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        messages = [
            {"role": "user", "content": ex["instruction"]},
            {"role": "assistant", "content": ex["output"]},
        ]
        try:
            token_ids = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
        except Exception:
            text = ex["instruction"] + "\n" + ex["output"]
            token_ids = self.tokenizer.encode(text)

        # Truncate/pad
        if len(token_ids) > self.max_seq_length:
            token_ids = token_ids[:self.max_seq_length]

        seq_len = len(token_ids)
        pad_len = self.max_seq_length - seq_len
        pad_id = self.tokenizer.pad_token_id or 0

        input_ids = token_ids + [pad_id] * pad_len
        attention_mask = [1] * seq_len + [0] * pad_len
        labels = token_ids + [-100] * pad_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# ──────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────

def train_run(model, dataloader, run_name, num_steps=NUM_TRAIN_STEPS):
    """Run training and collect metrics."""
    print(f"\n  --- {run_name} ---")

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    losses = []
    step_times = []
    total_tokens = 0
    data_load_time = 0

    step = 0
    epoch = 0

    while step < num_steps:
        epoch += 1
        data_start = time.perf_counter()
        for batch in dataloader:
            if step >= num_steps:
                break

            data_elapsed = time.perf_counter() - data_start
            data_load_time += data_elapsed

            # Move to GPU
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            step_start = time.perf_counter()

            # Forward
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step_elapsed = time.perf_counter() - step_start
            step_times.append(step_elapsed)
            losses.append(loss.item())
            total_tokens += attention_mask.sum().item()

            step += 1
            if step % 50 == 0:
                avg_loss = sum(losses[-50:]) / min(len(losses), 50)
                tokens_per_sec = total_tokens / sum(step_times)
                print(f"    Step {step}/{num_steps} | Loss: {avg_loss:.4f} | {tokens_per_sec:.0f} tok/s")

            data_start = time.perf_counter()

    total_train_time = sum(step_times)
    avg_loss = sum(losses[-50:]) / min(len(losses), 50)
    tokens_per_sec = total_tokens / total_train_time

    results = {
        "run_name": run_name,
        "steps": step,
        "final_loss": avg_loss,
        "first_loss": losses[0] if losses else 0,
        "total_train_time_sec": total_train_time,
        "data_load_time_sec": data_load_time,
        "tokens_per_sec": tokens_per_sec,
        "total_tokens": int(total_tokens),
        "loss_curve": losses,
    }

    print(f"    Final loss:     {avg_loss:.4f}")
    print(f"    Train time:     {total_train_time:.2f}s")
    print(f"    Data load time: {data_load_time:.2f}s")
    print(f"    Throughput:     {tokens_per_sec:.0f} tokens/sec")

    return results


# ──────────────────────────────────────────────────────────────────────
# Main: A/B Test
# ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("QubGPU NDP — Proof of Concept A/B Training Test")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")
        print(f"VRAM:   {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # Step 1: Generate dataset
    generate_dataset()

    # Step 2: Load tokenizer
    print(f"\n{'='*60}")
    print(f"Loading model & tokenizer: {MODEL_NAME}")
    print(f"{'='*60}")
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Step 3: Convert to .qubgpu
    convert_to_qubgpu(tokenizer)

    # Step 4: Load model (small enough for quick PoC)
    print(f"\n  Loading model to {DEVICE}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, 
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).to(DEVICE)

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Parameters: {param_count:.0f}M")
    if DEVICE == "cuda":
        mem_used = torch.cuda.memory_allocated() / 1e9
        print(f"  VRAM used:  {mem_used:.1f} GB")

    # Save initial state so all runs start from same weights
    init_state = {k: v.clone() for k, v in model.state_dict().items()}

    all_results = {}

    # ── Run A: Standard JSONL DataLoader ──
    print(f"\n{'='*60}")
    print("Run A: Standard JSONL DataLoader (BASELINE)")
    print(f"{'='*60}")

    jsonl_dataset = JSONLDataset(JSONL_PATH, tokenizer, max_seq_length=MAX_SEQ_LEN)
    jsonl_loader = DataLoader(jsonl_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    model.load_state_dict(init_state)
    results_a = train_run(model, jsonl_loader, "JSONL Baseline")
    all_results["run_a_jsonl"] = results_a

    del jsonl_dataset, jsonl_loader
    gc.collect()
    torch.cuda.empty_cache()

    # ── Run B: QubGPU NDP DataLoader ──
    print(f"\n{'='*60}")
    print("Run B: QubGPU NDP DataLoader (PROTOCOL)")
    print(f"{'='*60}")

    qubgpu_loader, qubgpu_dataset = create_dataloader(
        QUBGPU_PATH,
        batch_size=BATCH_SIZE,
        max_seq_length=MAX_SEQ_LEN,
        pad_token_id=tokenizer.pad_token_id or 0,
        crc_drop_rate=0.0,
        shuffle=True,
        num_workers=0,
    )

    model.load_state_dict(init_state)
    results_b = train_run(model, qubgpu_loader, "QubGPU NDP (0% drop)")
    all_results["run_b_qubgpu"] = results_b

    qubgpu_dataset.close()
    del qubgpu_loader, qubgpu_dataset
    gc.collect()
    torch.cuda.empty_cache()

    # ── Run C: QubGPU NDP with 5% CRC-Drop ──
    print(f"\n{'='*60}")
    print("Run C: QubGPU NDP with 5% CRC-Drop (ROBUSTNESS)")
    print(f"{'='*60}")

    qubgpu_loader_c, qubgpu_dataset_c = create_dataloader(
        QUBGPU_PATH,
        batch_size=BATCH_SIZE,
        max_seq_length=MAX_SEQ_LEN,
        pad_token_id=tokenizer.pad_token_id or 0,
        crc_drop_rate=0.05,
        shuffle=True,
        num_workers=0,
    )

    model.load_state_dict(init_state)
    results_c = train_run(model, qubgpu_loader_c, "QubGPU NDP (5% CRC-Drop)")
    all_results["run_c_qubgpu_drop"] = results_c

    qubgpu_dataset_c.close()

    # ── Summary ──
    print(f"\n{'='*60}")
    print("PROOF OF CONCEPT RESULTS")
    print(f"{'='*60}")
    print(f"{'Metric':<25} {'A: JSONL':>15} {'B: QubGPU':>15} {'C: QubGPU+Drop':>15}")
    print(f"{'-'*70}")
    print(f"{'Final Loss':<25} {results_a['final_loss']:>15.4f} {results_b['final_loss']:>15.4f} {results_c['final_loss']:>15.4f}")
    print(f"{'First Loss':<25} {results_a['first_loss']:>15.4f} {results_b['first_loss']:>15.4f} {results_c['first_loss']:>15.4f}")
    print(f"{'Train Time (s)':<25} {results_a['total_train_time_sec']:>15.2f} {results_b['total_train_time_sec']:>15.2f} {results_c['total_train_time_sec']:>15.2f}")
    print(f"{'Data Load Time (s)':<25} {results_a['data_load_time_sec']:>15.2f} {results_b['data_load_time_sec']:>15.2f} {results_c['data_load_time_sec']:>15.2f}")
    print(f"{'Tokens/sec':<25} {results_a['tokens_per_sec']:>15.0f} {results_b['tokens_per_sec']:>15.0f} {results_c['tokens_per_sec']:>15.0f}")

    # Data loading speedup
    if results_a['data_load_time_sec'] > 0:
        speedup_b = results_a['data_load_time_sec'] / max(results_b['data_load_time_sec'], 0.001)
        speedup_c = results_a['data_load_time_sec'] / max(results_c['data_load_time_sec'], 0.001)
        print(f"{'Data Load Speedup':<25} {'1.0x (base)':>15} {f'{speedup_b:.1f}x':>15} {f'{speedup_c:.1f}x':>15}")

    # Save strip loss_curve for compact json
    for key in all_results:
        curve = all_results[key].pop("loss_curve", [])
        all_results[key]["loss_curve_samples"] = curve[::10]  # Every 10th step

    all_results["config"] = {
        "model": MODEL_NAME,
        "dataset_size": DATASET_SIZE,
        "max_seq_len": MAX_SEQ_LEN,
        "batch_size": BATCH_SIZE,
        "num_steps": NUM_TRAIN_STEPS,
        "lr": LEARNING_RATE,
        "device": DEVICE,
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")
    print(f"\n{'='*60}")
    print("PROOF OF CONCEPT COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
