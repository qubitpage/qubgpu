"""
Download and combine real coding datasets from HuggingFace to create 500MB+ training data.
Uses open-source instruction-tuning datasets for code.
"""

import json
import os
import sys
import time
import hashlib
import random

OUTPUT_DIR = "/opt/qubgpu/datasets"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "large_coding_dataset.jsonl")
TARGET_MB = 600

def download_dataset(name, split="train", streaming=True):
    """Download a HuggingFace dataset."""
    from datasets import load_dataset
    print(f"  Loading {name} ({split})...")
    try:
        ds = load_dataset(name, split=split, streaming=streaming, trust_remote_code=True)
        return ds
    except Exception as e:
        print(f"  SKIP {name}: {e}")
        return None

def process_sahil(example):
    """Process sahil2801/CodeAlpaca-20k format: instruction, input, output"""
    instr = example.get("instruction", "")
    inp = example.get("input", "")
    out = example.get("output", "")
    if not instr or not out or len(out) < 20:
        return None
    if inp:
        instr = f"{instr}\n\nInput:\n{inp}"
    return {"instruction": instr, "output": out}

def process_iamtarun(example):
    """Process iamtarun/python_code_instructions_18k_alpaca format"""
    instr = example.get("instruction", "") or example.get("prompt", "")
    out = example.get("output", "") or example.get("response", "")
    if not instr or not out or len(out) < 20:
        return None
    return {"instruction": instr, "output": out}

def process_generic(example):
    """Process generic instruction/output datasets"""
    # Try multiple field name conventions
    instr = (example.get("instruction", "") or example.get("prompt", "") or 
             example.get("question", "") or example.get("input", "") or "")
    out = (example.get("output", "") or example.get("response", "") or 
           example.get("answer", "") or example.get("completion", "") or "")
    
    # Some datasets use messages format
    if not instr and "messages" in example:
        msgs = example["messages"]
        if isinstance(msgs, list) and len(msgs) >= 2:
            instr = msgs[0].get("content", "") if isinstance(msgs[0], dict) else str(msgs[0])
            out = msgs[1].get("content", "") if isinstance(msgs[1], dict) else str(msgs[1])
    
    # Some use conversation format
    if not instr and "conversations" in example:
        convs = example["conversations"]
        if isinstance(convs, list) and len(convs) >= 2:
            instr = convs[0].get("value", "") if isinstance(convs[0], dict) else str(convs[0])
            out = convs[1].get("value", "") if isinstance(convs[1], dict) else str(convs[1])
    
    if not instr or not out or len(out) < 20:
        return None
    return {"instruction": instr.strip(), "output": out.strip()}

def process_evol(example):
    """Process WizardLM/evol-instruct style"""
    instr = example.get("instruction", "") or example.get("question", "")
    out = example.get("output", "") or example.get("response", "")
    if not instr or not out or len(out) < 30:
        return None
    # Filter for coding-related
    code_keywords = ["code", "function", "class", "program", "algorithm", "implement", 
                     "write", "create", "develop", "build", "design", "api", "database",
                     "sql", "python", "javascript", "typescript", "php", "html", "css",
                     "react", "laravel", "docker", "git", "test", "debug", "error",
                     "array", "string", "list", "dict", "object", "variable", "loop",
                     "method", "module", "import", "export", "return", "async", "await"]
    text_lower = (instr + " " + out).lower()
    if any(kw in text_lower for kw in code_keywords):
        return {"instruction": instr.strip(), "output": out.strip()}
    return None

# Dataset sources - ordered by quality/relevance
DATASETS = [
    # Primary coding datasets
    ("sahil2801/CodeAlpaca-20k", "train", process_sahil, None),
    ("iamtarun/python_code_instructions_18k_alpaca", "train", process_iamtarun, None),
    ("TokenBender/code_instructions_122k_alpaca_style", "train", process_generic, None),
    ("nickrosh/Evol-Instruct-Code-80k-v1", "train", process_generic, None),
    ("m-a-p/CodeFeedback-Filtered-Instruction", "train", process_generic, None),
    ("bigcode/self-oss-instruct-sc2-exec-filter-50k", "train", process_generic, None),
    ("ajibawa-2023/Code-290k-ShareGPT", "train", process_generic, None),
    ("flytech/python-scripts-validation", "train", process_generic, None),
    ("Nan-Do/code-search-net-python", "train", process_generic, None),
]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    total_bytes = 0
    count = 0
    target_bytes = TARGET_MB * 1024 * 1024
    seen = set()
    start = time.time()
    
    print(f"Target: {TARGET_MB}MB ({target_bytes:,} bytes)")
    print(f"Output: {OUTPUT_FILE}\n")
    
    with open(OUTPUT_FILE, "w") as f:
        for ds_name, split, processor, subset in DATASETS:
            if total_bytes >= target_bytes:
                break
            
            print(f"\n{'='*60}")
            print(f"Dataset: {ds_name}")
            print(f"{'='*60}")
            
            try:
                ds = download_dataset(ds_name, split=split)
                if ds is None:
                    continue
                
                ds_count = 0
                ds_skip = 0
                
                for example in ds:
                    if total_bytes >= target_bytes:
                        break
                    
                    result = processor(example)
                    if result is None:
                        ds_skip += 1
                        continue
                    
                    # Dedup by instruction hash
                    h = hashlib.md5(result["instruction"][:200].encode()).hexdigest()[:16]
                    if h in seen:
                        ds_skip += 1
                        continue
                    seen.add(h)
                    
                    # Truncate very long outputs to save space (max ~4K tokens worth)
                    if len(result["output"]) > 8000:
                        result["output"] = result["output"][:8000]
                    
                    line = json.dumps(result, ensure_ascii=False) + "\n"
                    f.write(line)
                    total_bytes += len(line.encode("utf-8"))
                    count += 1
                    ds_count += 1
                    
                    if ds_count % 5000 == 0:
                        mb = total_bytes / 1024 / 1024
                        pct = total_bytes / target_bytes * 100
                        print(f"  {ds_name}: {ds_count:,} added ({ds_skip:,} skipped) | Total: {count:,} | {mb:.1f}MB ({pct:.1f}%)")
                
                mb = total_bytes / 1024 / 1024
                print(f"  Finished {ds_name}: +{ds_count:,} examples ({ds_skip:,} skipped) | Running total: {count:,} | {mb:.1f}MB")
                
            except Exception as e:
                print(f"  ERROR with {ds_name}: {e}")
                continue
    
    elapsed = time.time() - start
    final_mb = total_bytes / 1024 / 1024
    
    print(f"\n{'='*60}")
    print(f"COMPLETE!")
    print(f"{'='*60}")
    print(f"Examples: {count:,}")
    print(f"Size:     {final_mb:.1f}MB")
    print(f"Time:     {elapsed:.0f}s")
    print(f"Unique:   {len(seen):,} instruction hashes")
    print(f"Output:   {OUTPUT_FILE}")
    
    return OUTPUT_FILE, count, final_mb


if __name__ == "__main__":
    main()
