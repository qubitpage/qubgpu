#!/usr/bin/env python3
"""
Real A/B Training Benchmark — JSONL vs NDP (.qubgpu)
Trains both pipelines on same data, same hyperparameters, measures real metrics.
"""
import os, sys, json, time, torch, gc
sys.path.insert(0, "/opt/qubgpu")

from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

# ── Config ──
BASE_MODEL = "/opt/qubgpu/models/qwen-1.5b-base"
JSONL_PATH = "/opt/qubgpu/datasets/large_coding_dataset.jsonl"
QUBGPU_PATH = "/opt/qubgpu/datasets/large_coding_dataset.qubgpu"
MAX_SEQ_LEN = 512
BATCH_SIZE = 2
GRAD_ACCUM = 8
LR = 2e-4
STEPS = 200  # enough to converge and compare
LORA_R = 16
LORA_ALPHA = 32
LOG_EVERY = 10
EVAL_PROMPTS = [
    "Write a Python function to check if a number is prime.",
    "Write a function to reverse a linked list in Python.",
    "Implement binary search in Python.",
    "Write a Python function to find the longest common subsequence.",
    "Create a Python class for a stack with push, pop, and peek methods.",
    "Write a Python function to merge two sorted arrays.",
]

def get_gpu_mem():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3
    return 0

def load_base_model():
    """Load fresh base model with 4-bit quantization."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", dtype=torch.bfloat16,
    )
    lora = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora)
    model.train()
    return model, tokenizer

def create_jsonl_dataset(tokenizer):
    """Create traditional JSONL dataset that tokenizes on-the-fly."""
    from torch.utils.data import Dataset as TorchDataset
    class JsonlDataset(TorchDataset):
        def __init__(self, path, tok, max_len):
            self.examples = []
            with open(path) as f:
                for i, line in enumerate(f):
                    if i >= 50000:  # Use 50K examples for fair comparison
                        break
                    line = line.strip()
                    if line:
                        try: self.examples.append(json.loads(line))
                        except: pass
            self.tok = tok
            self.max_len = max_len
            print(f"  JSONL dataset: {len(self.examples)} examples loaded")

        def __len__(self): return len(self.examples)

        def __getitem__(self, idx):
            ex = self.examples[idx]
            messages = []
            if ex.get("system_prompt"):
                messages.append({"role": "system", "content": ex["system_prompt"]})
            instr = ex.get("instruction") or ex.get("input") or ex.get("query") or ""
            output = ex.get("output") or ex.get("response") or ex.get("answer") or ""
            messages.append({"role": "user", "content": instr})
            messages.append({"role": "assistant", "content": output})
            try:
                ids = self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
                if hasattr(ids, 'input_ids'):
                    ids = ids.input_ids[0].tolist() if hasattr(ids.input_ids[0], 'tolist') else list(ids.input_ids[0])
                elif hasattr(ids, 'tolist'):
                    ids = ids.tolist()
                elif not isinstance(ids, list):
                    ids = list(ids)
            except:
                ids = self.tok.encode(instr + "\n" + output)
            ids = ids[:self.max_len]
            pad_len = self.max_len - len(ids)
            input_ids = ids + [self.tok.pad_token_id or 0] * pad_len
            attention_mask = [1] * len(ids) + [0] * pad_len
            labels = ids + [-100] * pad_len
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
    return JsonlDataset(JSONL_PATH, tokenizer, MAX_SEQ_LEN)

def create_ndp_dataset():
    """Create NDP zero-copy dataset from .qubgpu binary."""
    from training.dataloader import QubGPUDataset
    ds = QubGPUDataset(QUBGPU_PATH, max_seq_length=MAX_SEQ_LEN, pad_token_id=0, crc_drop_rate=0.0)
    print(f"  NDP dataset: {len(ds)} groups loaded (mmap, zero-copy)")
    return ds

def create_ndp_crc_dataset():
    """NDP dataset with 5% CRC-Drop augmentation."""
    from training.dataloader import QubGPUDataset
    ds = QubGPUDataset(QUBGPU_PATH, max_seq_length=MAX_SEQ_LEN, pad_token_id=0, crc_drop_rate=0.05)
    print(f"  NDP+CRC dataset: {len(ds)} groups loaded (5% CRC-Drop)")
    return ds

def train_pipeline(name, model, tokenizer, dataset, steps):
    """Train for N steps, return metrics."""
    print(f"\n{'='*60}")
    print(f"TRAINING: {name}")
    print(f"{'='*60}")

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    # Warm up
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    loss_log = []
    total_tokens = 0
    start = time.time()
    step = 0
    data_load_time = 0
    train_time = 0

    model.train()
    for epoch in range(100):  # enough epochs to reach target steps
        t_data_start = time.time()
        for batch_idx, batch in enumerate(loader):
            data_load_time += time.time() - t_data_start

            batch = {k: v.to(model.device) for k, v in batch.items()}
            t_train_start = time.time()

            outputs = model(**batch)
            loss = outputs.loss
            loss = loss / GRAD_ACCUM
            loss.backward()

            if (batch_idx + 1) % GRAD_ACCUM == 0:
                optimizer.step()
                optimizer.zero_grad()
                step += 1
                actual_loss = loss.item() * GRAD_ACCUM
                tokens_in_batch = (batch["attention_mask"].sum().item()) * GRAD_ACCUM
                total_tokens += tokens_in_batch

                train_time += time.time() - t_train_start

                loss_log.append({
                    "step": step, "loss": round(actual_loss, 4),
                    "elapsed_sec": round(time.time() - start, 1),
                    "tokens_per_sec": round(total_tokens / (time.time() - start), 0),
                    "vram_gb": round(get_gpu_mem(), 2),
                })

                if step % LOG_EVERY == 0:
                    elapsed = time.time() - start
                    tps = total_tokens / elapsed
                    print(f"  Step {step}/{steps} | Loss: {actual_loss:.4f} | {tps:.0f} tok/s | VRAM: {get_gpu_mem():.1f}GB | {elapsed:.1f}s")

                if step >= steps:
                    break
            else:
                train_time += time.time() - t_train_start

            t_data_start = time.time()
        if step >= steps:
            break

    elapsed = time.time() - start
    final_loss = loss_log[-1]["loss"] if loss_log else 0
    avg_tps = total_tokens / elapsed if elapsed > 0 else 0

    print(f"\n  DONE: {name}")
    print(f"  Steps: {step}, Loss: {final_loss:.4f}")
    print(f"  Time: {elapsed:.1f}s, Tokens/sec: {avg_tps:.0f}")
    print(f"  Data load time: {data_load_time:.1f}s ({data_load_time/elapsed*100:.1f}%)")
    print(f"  Train compute time: {train_time:.1f}s ({train_time/elapsed*100:.1f}%)")

    return {
        "name": name,
        "steps": step,
        "final_loss": round(final_loss, 4),
        "total_time_sec": round(elapsed, 1),
        "tokens_per_sec": round(avg_tps, 0),
        "total_tokens": total_tokens,
        "data_load_time_sec": round(data_load_time, 1),
        "train_compute_time_sec": round(train_time, 1),
        "data_load_pct": round(data_load_time / elapsed * 100, 1),
        "vram_gb": round(get_gpu_mem(), 2),
        "loss_log": loss_log,
    }

def evaluate_model(model, tokenizer, name):
    """Evaluate model quality on coding prompts."""
    model.eval()
    results = []
    for prompt in EVAL_PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        if hasattr(inputs, 'input_ids'):
            input_ids = inputs.input_ids.to(model.device)
        elif isinstance(inputs, torch.Tensor):
            input_ids = inputs.to(model.device)
        else:
            input_ids = torch.tensor([inputs], dtype=torch.long).to(model.device)

        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids, max_new_tokens=200,
                temperature=0.7, do_sample=True, pad_token_id=tokenizer.pad_token_id,
            )
        gen_time = time.time() - t0
        new_tokens = out.shape[1] - input_ids.shape[1]
        response = tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)

        # Quality scoring
        quality = 0.0
        resp_lower = response.lower()
        if "def " in resp_lower or "class " in resp_lower: quality += 0.3
        if "return " in resp_lower: quality += 0.2
        if len(response) > 50: quality += 0.2
        if "```" not in prompt.lower() and ("for " in resp_lower or "while " in resp_lower or "if " in resp_lower): quality += 0.15
        if len(response) > 100: quality += 0.15

        results.append({
            "prompt": prompt,
            "tokens": new_tokens,
            "time": round(gen_time, 2),
            "quality": round(quality, 2),
            "response_preview": response[:200],
        })
    model.train()

    avg_q = sum(r["quality"] for r in results) / len(results) if results else 0
    print(f"  {name} avg quality: {avg_q:.3f}")
    return results, round(avg_q, 3)

def main():
    print("=" * 60)
    print("QubGPU Real A/B Training Benchmark")
    print(f"Model: {BASE_MODEL}")
    print(f"Steps: {STEPS}, Batch: {BATCH_SIZE}×{GRAD_ACCUM}, LR: {LR}")
    print(f"Seq Length: {MAX_SEQ_LEN}")
    print("=" * 60)

    results = {}

    # ── Pipeline A: Traditional JSONL ──
    print("\n[1/3] Loading model for JSONL training...")
    model_a, tok_a = load_base_model()
    print("[1/3] Creating JSONL dataset...")
    ds_jsonl = create_jsonl_dataset(tok_a)

    # Measure data loading speed
    print("[1/3] Measuring JSONL data loading speed...")
    t0 = time.time()
    sample_loader = torch.utils.data.DataLoader(ds_jsonl, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    samples_loaded = 0
    tokens_loaded = 0
    for batch in sample_loader:
        samples_loaded += BATCH_SIZE
        tokens_loaded += batch["attention_mask"].sum().item()
        if samples_loaded >= 400:
            break
    jsonl_load_time = time.time() - t0
    jsonl_load_sps = samples_loaded / jsonl_load_time
    jsonl_load_tps = tokens_loaded / jsonl_load_time
    print(f"  JSONL loading: {jsonl_load_sps:.0f} samples/sec, {jsonl_load_tps:.0f} tokens/sec ({jsonl_load_time:.2f}s)")

    print("[1/3] Training with JSONL...")
    res_a = train_pipeline("Traditional JSONL", model_a, tok_a, ds_jsonl, STEPS)
    print("[1/3] Evaluating JSONL model...")
    eval_a, quality_a = evaluate_model(model_a, tok_a, "JSONL")
    res_a["quality"] = quality_a
    results["jsonl"] = res_a

    # Save JSONL model
    save_a = Path("/opt/qubgpu/models/benchmark_jsonl_lora")
    model_a.save_pretrained(str(save_a))
    tok_a.save_pretrained(str(save_a))
    print(f"  Saved JSONL model to {save_a}")

    # Free memory
    del model_a, tok_a, ds_jsonl, sample_loader
    gc.collect()
    torch.cuda.empty_cache()

    # ── Pipeline B: NDP Zero-Copy ──
    print("\n[2/3] Loading model for NDP training...")
    model_b, tok_b = load_base_model()
    print("[2/3] Creating NDP dataset...")
    ds_ndp = create_ndp_dataset()

    # Measure NDP loading speed
    print("[2/3] Measuring NDP data loading speed...")
    t0 = time.time()
    sample_loader = torch.utils.data.DataLoader(ds_ndp, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    samples_loaded = 0
    tokens_loaded = 0
    for batch in sample_loader:
        samples_loaded += BATCH_SIZE
        tokens_loaded += batch["attention_mask"].sum().item()
        if samples_loaded >= 400:
            break
    ndp_load_time = time.time() - t0
    ndp_load_sps = samples_loaded / ndp_load_time
    ndp_load_tps = tokens_loaded / ndp_load_time
    print(f"  NDP loading: {ndp_load_sps:.0f} samples/sec, {ndp_load_tps:.0f} tokens/sec ({ndp_load_time:.2f}s)")

    print("[2/3] Training with NDP...")
    res_b = train_pipeline("NDP Zero-Copy", model_b, tok_b, ds_ndp, STEPS)
    print("[2/3] Evaluating NDP model...")
    eval_b, quality_b = evaluate_model(model_b, tok_b, "NDP")
    res_b["quality"] = quality_b
    results["ndp"] = res_b

    # Save NDP model
    save_b = Path("/opt/qubgpu/models/benchmark_ndp_lora")
    model_b.save_pretrained(str(save_b))
    tok_b.save_pretrained(str(save_b))
    print(f"  Saved NDP model to {save_b}")

    del model_b, tok_b, ds_ndp, sample_loader
    gc.collect()
    torch.cuda.empty_cache()

    # ── Pipeline B+: NDP + CRC-Drop ──
    print("\n[3/3] Loading model for NDP+CRC-Drop training...")
    model_c, tok_c = load_base_model()
    print("[3/3] Creating NDP+CRC-Drop dataset...")
    ds_crc = create_ndp_crc_dataset()

    print("[3/3] Training with NDP+CRC-Drop 5%...")
    res_c = train_pipeline("NDP + CRC-Drop 5%", model_c, tok_c, ds_crc, STEPS)
    print("[3/3] Evaluating NDP+CRC-Drop model...")
    eval_c, quality_c = evaluate_model(model_c, tok_c, "NDP+CRC")
    res_c["quality"] = quality_c
    results["ndp_crc"] = res_c

    # Save CRC model
    save_c = Path("/opt/qubgpu/models/benchmark_ndp_crc_lora")
    model_c.save_pretrained(str(save_c))
    tok_c.save_pretrained(str(save_c))
    print(f"  Saved NDP+CRC model to {save_c}")

    del model_c, tok_c, ds_crc
    gc.collect()
    torch.cuda.empty_cache()

    # ── Build final benchmark JSON ──
    data_loading_speedup = round(ndp_load_sps / jsonl_load_sps, 1) if jsonl_load_sps > 0 else 0
    token_loading_speedup = round(ndp_load_tps / jsonl_load_tps, 1) if jsonl_load_tps > 0 else 0
    training_speedup = round(res_b["tokens_per_sec"] / res_a["tokens_per_sec"], 2) if res_a["tokens_per_sec"] > 0 else 0

    benchmark = {
        "config": {
            "model": BASE_MODEL,
            "dataset": "large_coding_dataset (585K examples, 954MB)",
            "gpu": "NVIDIA RTX 3090 24GB",
            "max_seq_length": MAX_SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
            "learning_rate": LR,
            "lora_rank": LORA_R,
            "steps": STEPS,
        },
        "data_loading_a": {
            "name": "Traditional JSONL (tokenize on-the-fly)",
            "samples": 400,
            "time_sec": round(jsonl_load_time, 3),
            "samples_per_sec": round(jsonl_load_sps, 1),
            "tokens_per_sec": round(jsonl_load_tps, 0),
        },
        "data_loading_b": {
            "name": "NDP Zero-Copy (.qubgpu, mmap)",
            "samples": 400,
            "time_sec": round(ndp_load_time, 3),
            "samples_per_sec": round(ndp_load_sps, 1),
            "tokens_per_sec": round(ndp_load_tps, 0),
        },
        "training_a": {
            "name": "Traditional JSONL Training",
            "steps": res_a["steps"],
            "final_loss": res_a["final_loss"],
            "total_time_sec": res_a["total_time_sec"],
            "tokens_per_sec": res_a["tokens_per_sec"],
            "data_load_pct": res_a["data_load_pct"],
            "quality": quality_a,
        },
        "training_b": {
            "name": "NDP Zero-Copy Training",
            "steps": res_b["steps"],
            "final_loss": res_b["final_loss"],
            "total_time_sec": res_b["total_time_sec"],
            "tokens_per_sec": res_b["tokens_per_sec"],
            "data_load_pct": res_b["data_load_pct"],
            "quality": quality_b,
        },
        "training_b_crc": {
            "name": "NDP + CRC-Drop 5% Training",
            "steps": res_c["steps"],
            "final_loss": res_c["final_loss"],
            "total_time_sec": res_c["total_time_sec"],
            "tokens_per_sec": res_c["tokens_per_sec"],
            "data_load_pct": res_c["data_load_pct"],
            "quality": quality_c,
        },
        "eval_a": eval_a,
        "eval_b": eval_b,
        "eval_b_crc": eval_c,
        "summary": {
            "data_loading_speedup": data_loading_speedup,
            "token_loading_speedup": token_loading_speedup,
            "training_speedup": training_speedup,
            "quality_jsonl": quality_a,
            "quality_ndp": quality_b,
            "quality_ndp_crc_drop": quality_c,
            "training_steps": STEPS,
            "training_final_loss_jsonl": res_a["final_loss"],
            "training_final_loss_ndp": res_b["final_loss"],
            "training_time_jsonl_sec": res_a["total_time_sec"],
            "training_time_ndp_sec": res_b["total_time_sec"],
            "dataset_size_mb": 954,
            "dataset_examples": 585487,
        },
        "loss_log_jsonl": res_a["loss_log"],
        "loss_log_ndp": res_b["loss_log"],
        "loss_log_ndp_crc": res_c["loss_log"],
    }

    out_path = "/opt/qubgpu/benchmarks/real_benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(benchmark, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"\nData Loading (400 samples):")
    print(f"  JSONL: {jsonl_load_sps:.0f} samples/sec, {jsonl_load_tps:.0f} tok/s ({jsonl_load_time:.2f}s)")
    print(f"  NDP:   {ndp_load_sps:.0f} samples/sec, {ndp_load_tps:.0f} tok/s ({ndp_load_time:.2f}s)")
    print(f"  Speedup: {data_loading_speedup}×")
    print(f"\nTraining ({STEPS} steps):")
    print(f"  JSONL:     {res_a['tokens_per_sec']:.0f} tok/s, loss={res_a['final_loss']:.4f}, {res_a['total_time_sec']:.1f}s, quality={quality_a:.3f}")
    print(f"  NDP:       {res_b['tokens_per_sec']:.0f} tok/s, loss={res_b['final_loss']:.4f}, {res_b['total_time_sec']:.1f}s, quality={quality_b:.3f}")
    print(f"  NDP+CRC:   {res_c['tokens_per_sec']:.0f} tok/s, loss={res_c['final_loss']:.4f}, {res_c['total_time_sec']:.1f}s, quality={quality_c:.3f}")
    print(f"  Training speedup: {training_speedup}×")

if __name__ == "__main__":
    main()
