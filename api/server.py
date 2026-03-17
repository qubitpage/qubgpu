"""
QubGPU API Server — FastAPI backend for the NDP training platform.

Endpoints:
  - /api/datasets          — Upload, list, convert, preview datasets
  - /api/training          — Start/stop/monitor training
  - /api/chat              — Chat with the trained model (SSE streaming)
  - /api/protocol          — Protocol stats and benchmarks
  - /api/gpu               — GPU status
"""

import os
import sys
import json
import time
import struct
import asyncio
import uuid
import threading
import traceback
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

sys.path.insert(0, "/opt/qubgpu")
from protocol.qubgpu import (
    KnowledgePacket, QubGPUFile, Source, Destination, PayloadType, crc16
)
from training.convert import tokens_to_payload, payload_to_tokens

# ──────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────

DATASETS_DIR = Path("/opt/qubgpu/datasets")
MODELS_DIR = Path("/opt/qubgpu/models")
UPLOADS_DIR = Path("/opt/qubgpu/uploads")
LOGS_DIR = Path("/opt/qubgpu/logs")

for d in [DATASETS_DIR, MODELS_DIR, UPLOADS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────
# App
# ──────────────────────────────────────────────────────────────────────

app = FastAPI(title="QubGPU API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
training_state = {
    "status": "idle",  # idle, converting, training, completed, error
    "progress": 0,
    "epoch": 0,
    "total_epochs": 0,
    "step": 0,
    "total_steps": 0,
    "loss": 0.0,
    "loss_history": [],
    "packets_per_sec": 0,
    "crc_drops": 0,
    "dataset_id": None,
    "model_name": None,
    "started_at": None,
    "elapsed": 0,
    "error": None,
    "gpu_util": 0,
    "gpu_mem_used": 0,
    "gpu_mem_total": 0,
    "gpu_temp": 0,
}

model_state = {
    "loaded": False,
    "model": None,
    "tokenizer": None,
    "model_name": None,
    "adapter_name": "",
    "loading": False,
}

# Reset stale loading state on startup (e.g. after server restart mid-load)
model_state["loading"] = False


@app.on_event("startup")
async def auto_load_model():
    """Auto-load the trained model + LoRA adapter on server startup."""
    base_path = MODELS_DIR / "qwen-1.5b-base"
    adapter_path = MODELS_DIR / "large_coding_lora"
    if base_path.exists() and adapter_path.exists():
        def do_load():
            try:
                # Check if another GPU-heavy process is running (benchmark, training)
                import subprocess as sp
                try:
                    r = sp.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                    for line in r.stdout.strip().split('\n'):
                        if line.strip():
                            parts = line.split(',')
                            if len(parts) >= 2 and int(parts[1].strip()) > 2000:
                                print(f"Auto-load skipped: another GPU process using {parts[1].strip()}MB VRAM")
                                return
                except Exception:
                    pass

                from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
                from peft import PeftModel
                model_state["loading"] = True
                tokenizer = AutoTokenizer.from_pretrained(str(base_path), trust_remote_code=True)
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                base = AutoModelForCausalLM.from_pretrained(
                    str(base_path), quantization_config=bnb_config,
                    device_map="auto", dtype=torch.bfloat16,
                )
                model = PeftModel.from_pretrained(base, str(adapter_path))
                model.eval()
                model_state["model"] = model
                model_state["tokenizer"] = tokenizer
                model_state["model_name"] = f"{base_path.name} + {adapter_path.name}"
                model_state["adapter_name"] = adapter_path.name
                model_state["loaded"] = True
                model_state["loading"] = False
                print(f"Auto-loaded model: {model_state['model_name']}")
            except Exception as e:
                model_state["loading"] = False
                model_state["loaded"] = False
                print(f"Auto-load failed: {e}")
                traceback.print_exc()
        threading.Thread(target=do_load, daemon=True).start()


# ──────────────────────────────────────────────────────────────────────
# GPU Status
# ──────────────────────────────────────────────────────────────────────

def get_gpu_info():
    if not torch.cuda.is_available():
        return {"available": False}
    try:
        props = torch.cuda.get_device_properties(0)
        mem_alloc = torch.cuda.memory_allocated(0) / 1024**3
        mem_total = props.total_memory / 1024**3
        return {
            "available": True,
            "name": props.name,
            "cuda_cores": props.multi_processor_count * 128,
            "memory_total_gb": round(mem_total, 1),
            "memory_used_gb": round(mem_alloc, 1),
            "memory_free_gb": round(mem_total - mem_alloc, 1),
            "compute_capability": f"{props.major}.{props.minor}",
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
    except Exception as e:
        return {"available": True, "error": str(e)}


@app.get("/api/gpu")
async def gpu_status():
    return get_gpu_info()


# ──────────────────────────────────────────────────────────────────────
# Dataset Management
# ──────────────────────────────────────────────────────────────────────

@app.get("/api/datasets")
async def list_datasets():
    datasets = []
    for f in sorted(DATASETS_DIR.iterdir()):
        if f.suffix == ".jsonl":
            line_count = sum(1 for _ in open(f))
            datasets.append({
                "id": f.stem,
                "name": f.name,
                "format": "jsonl",
                "size_bytes": f.stat().st_size,
                "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
                "examples": line_count,
                "converted": (DATASETS_DIR / f"{f.stem}.qubgpu").exists(),
                "created": f.stat().st_mtime,
            })
        elif f.suffix == ".qubgpu":
            try:
                info = QubGPUFile.info(str(f))
                datasets.append({
                    "id": f.stem,
                    "name": f.name,
                    "format": "qubgpu",
                    "size_bytes": f.stat().st_size,
                    "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
                    "packets": info["packet_count"],
                    "sources": info["sources"],
                    "created": f.stat().st_mtime,
                })
            except Exception:
                pass
    return {"datasets": datasets}


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No filename")

    allowed_ext = {".jsonl", ".json", ".csv", ".txt"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_ext:
        raise HTTPException(400, f"Unsupported format: {ext}. Allowed: {allowed_ext}")

    safe_name = "".join(c for c in Path(file.filename).stem if c.isalnum() or c in "-_")[:64]
    if not safe_name:
        safe_name = f"dataset_{int(time.time())}"

    dest = DATASETS_DIR / f"{safe_name}{ext}"
    counter = 1
    while dest.exists():
        dest = DATASETS_DIR / f"{safe_name}_{counter}{ext}"
        counter += 1

    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)

    # Count examples if JSONL
    examples = 0
    if ext == ".jsonl":
        try:
            with open(dest, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        d = json.loads(line)
                        if "instruction" in d and "output" in d:
                            examples += 1
        except Exception:
            pass

    return {
        "success": True,
        "id": dest.stem,
        "name": dest.name,
        "size_bytes": len(content),
        "examples": examples,
    }


@app.post("/api/datasets/{dataset_id}/convert")
async def convert_dataset(
    dataset_id: str,
    tokenizer_name: str = Form("Qwen/Qwen2.5-Coder-1.5B-Instruct"),
    max_tokens: int = Form(256),
):
    jsonl_path = DATASETS_DIR / f"{dataset_id}.jsonl"
    if not jsonl_path.exists():
        raise HTTPException(404, f"Dataset not found: {dataset_id}")

    output_path = DATASETS_DIR / f"{dataset_id}.qubgpu"

    # Run conversion in background
    training_state["status"] = "converting"
    training_state["error"] = None

    def do_convert():
        try:
            from training.convert import convert_jsonl_to_qubgpu
            stats = convert_jsonl_to_qubgpu(
                str(jsonl_path), str(output_path),
                tokenizer_name=tokenizer_name,
                max_tokens_per_packet=max_tokens,
            )
            training_state["status"] = "idle"
            # Save stats
            with open(DATASETS_DIR / f"{dataset_id}_stats.json", "w") as f:
                json.dump(stats, f, indent=2)
        except Exception as e:
            training_state["status"] = "error"
            training_state["error"] = str(e)
            traceback.print_exc()

    t = threading.Thread(target=do_convert, daemon=True)
    t.start()

    return {"success": True, "message": "Conversion started", "dataset_id": dataset_id}


@app.get("/api/datasets/{dataset_id}/preview")
async def preview_dataset(dataset_id: str, limit: int = 10):
    # Try .qubgpu first
    qubgpu_path = DATASETS_DIR / f"{dataset_id}.qubgpu"
    if qubgpu_path.exists():
        try:
            packets = QubGPUFile.read(str(qubgpu_path))
            preview = []
            for p in packets[:limit]:
                entry = {
                    "source": Source(p.source).name if p.source in Source._value2member_map_ else f"0x{p.source:02X}",
                    "destination": Destination(p.destination).name if p.destination in Destination._value2member_map_ else f"0x{p.destination:02X}",
                    "type": PayloadType(p.type_id).name if p.type_id in PayloadType._value2member_map_ else f"0x{p.type_id:02X}",
                    "payload_size": len(p.payload),
                    "hex_dump": p.hex_dump(max_payload=48),
                }
                if p.type_id == PayloadType.TOKEN_IDS and len(p.payload) >= 4:
                    group_id, seq_num, tokens = payload_to_tokens(p.payload)
                    entry["group_id"] = group_id
                    entry["seq_num"] = seq_num
                    entry["token_count"] = len(tokens)
                    entry["tokens_preview"] = tokens[:20]
                preview.append(entry)
            info = QubGPUFile.info(str(qubgpu_path))
            return {"format": "qubgpu", "info": info, "packets": preview}
        except Exception as e:
            raise HTTPException(500, str(e))

    # Try JSONL
    jsonl_path = DATASETS_DIR / f"{dataset_id}.jsonl"
    if jsonl_path.exists():
        examples = []
        with open(jsonl_path) as f:
            for i, line in enumerate(f):
                if i >= limit:
                    break
                line = line.strip()
                if line:
                    try:
                        examples.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return {"format": "jsonl", "examples": examples}

    raise HTTPException(404, "Dataset not found")


@app.delete("/api/datasets/{dataset_id}")
async def delete_dataset(dataset_id: str):
    deleted = []
    for ext in [".jsonl", ".qubgpu", "_stats.json"]:
        p = DATASETS_DIR / f"{dataset_id}{ext}"
        if p.exists():
            p.unlink()
            deleted.append(p.name)
    if not deleted:
        raise HTTPException(404, "Dataset not found")
    return {"success": True, "deleted": deleted}


# ──────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────

@app.post("/api/training/start")
async def start_training(
    dataset_id: str = Form(...),
    model_name: str = Form("Qwen/Qwen2.5-Coder-1.5B-Instruct"),
    epochs: int = Form(3),
    batch_size: int = Form(2),
    learning_rate: float = Form(2e-4),
    lora_rank: int = Form(16),
    lora_alpha: int = Form(32),
    max_seq_length: int = Form(2048),
    crc_drop_rate: float = Form(0.0),
    use_qubgpu: bool = Form(True),
):
    if training_state["status"] in ("training", "converting"):
        raise HTTPException(409, "Training already in progress")

    qubgpu_path = DATASETS_DIR / f"{dataset_id}.qubgpu"
    jsonl_path = DATASETS_DIR / f"{dataset_id}.jsonl"

    if use_qubgpu and not qubgpu_path.exists():
        raise HTTPException(400, "QubGPU dataset not found. Convert first.")
    if not use_qubgpu and not jsonl_path.exists():
        raise HTTPException(400, "JSONL dataset not found.")

    training_state.update({
        "status": "training",
        "progress": 0,
        "epoch": 0,
        "total_epochs": epochs,
        "step": 0,
        "total_steps": 0,
        "loss": 0.0,
        "loss_history": [],
        "packets_per_sec": 0,
        "crc_drops": 0,
        "dataset_id": dataset_id,
        "model_name": model_name,
        "started_at": time.time(),
        "elapsed": 0,
        "error": None,
    })

    def do_training():
        try:
            _run_training(
                dataset_id=dataset_id,
                model_name=model_name,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                max_seq_length=max_seq_length,
                crc_drop_rate=crc_drop_rate,
                use_qubgpu=use_qubgpu,
            )
        except Exception as e:
            training_state["status"] = "error"
            training_state["error"] = str(e)
            traceback.print_exc()

    t = threading.Thread(target=do_training, daemon=True)
    t.start()

    return {"success": True, "message": "Training started"}


def _run_training(
    dataset_id, model_name, epochs, batch_size,
    learning_rate, lora_rank, lora_alpha, max_seq_length,
    crc_drop_rate, use_qubgpu,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from peft import LoraConfig, get_peft_model, TaskType

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model in 4-bit
    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )

    # Apply LoRA
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load dataset
    if use_qubgpu:
        from training.dataloader import QubGPUDataset
        dataset = QubGPUDataset(
            str(DATASETS_DIR / f"{dataset_id}.qubgpu"),
            max_seq_length=max_seq_length,
            pad_token_id=tokenizer.pad_token_id or 0,
            crc_drop_rate=crc_drop_rate,
        )
    else:
        from torch.utils.data import Dataset as TorchDataset
        class JsonlDataset(TorchDataset):
            def __init__(self, path, tokenizer, max_len):
                self.examples = []
                with open(path) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                self.examples.append(json.loads(line))
                            except json.JSONDecodeError:
                                pass
                self.tokenizer = tokenizer
                self.max_len = max_len

            def __len__(self):
                return len(self.examples)

            def __getitem__(self, idx):
                ex = self.examples[idx]
                messages = []
                if ex.get("system_prompt"):
                    messages.append({"role": "system", "content": ex["system_prompt"]})
                messages.append({"role": "user", "content": ex["instruction"]})
                messages.append({"role": "assistant", "content": ex["output"]})
                try:
                    ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
                    if hasattr(ids, 'input_ids'):
                        ids = ids.input_ids[0].tolist() if hasattr(ids.input_ids[0], 'tolist') else list(ids.input_ids[0])
                    elif hasattr(ids, 'tolist'):
                        ids = ids.tolist()
                    elif not isinstance(ids, list):
                        ids = list(ids)
                except Exception:
                    text = ex.get("instruction", "") + "\n" + ex.get("output", "")
                    ids = self.tokenizer.encode(text)
                ids = ids[:self.max_len]
                pad_len = self.max_len - len(ids)
                input_ids = ids + [self.tokenizer.pad_token_id or 0] * pad_len
                attention_mask = [1] * len(ids) + [0] * pad_len
                labels = ids + [-100] * pad_len
                return {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }

        dataset = JsonlDataset(str(DATASETS_DIR / f"{dataset_id}.jsonl"), tokenizer, max_seq_length)

    total_steps = (len(dataset) // batch_size) * epochs
    training_state["total_steps"] = total_steps

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    model.train()
    global_step = 0
    start_time = time.time()

    for epoch in range(epochs):
        training_state["epoch"] = epoch + 1
        epoch_loss = 0
        batch_count = 0

        for batch in dataloader:
            batch = {k: v.to(model.device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            global_step += 1
            batch_count += 1
            epoch_loss += loss.item()
            elapsed = time.time() - start_time

            training_state.update({
                "step": global_step,
                "loss": round(loss.item(), 4),
                "progress": round(global_step / max(total_steps, 1) * 100, 1),
                "elapsed": round(elapsed, 1),
                "packets_per_sec": round(global_step * batch_size / max(elapsed, 0.001), 1),
            })
            training_state["loss_history"].append({
                "step": global_step,
                "loss": round(loss.item(), 4),
                "epoch": epoch + 1,
            })

            # Update GPU stats every 10 steps
            if global_step % 10 == 0:
                try:
                    import subprocess
                    r = subprocess.run(
                        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=5
                    )
                    parts = r.stdout.strip().split(", ")
                    if len(parts) == 4:
                        training_state["gpu_util"] = int(parts[0])
                        training_state["gpu_mem_used"] = int(parts[1])
                        training_state["gpu_mem_total"] = int(parts[2])
                        training_state["gpu_temp"] = int(parts[3])
                except Exception:
                    pass

            if global_step % 50 == 0:
                avg_loss = epoch_loss / batch_count
                print(f"  Step {global_step}/{total_steps} | Loss: {loss.item():.4f} | Avg: {avg_loss:.4f} | {training_state['packets_per_sec']:.0f} samples/sec")

    # Save model
    save_path = MODELS_DIR / f"{dataset_id}_lora"
    model.save_pretrained(str(save_path))
    tokenizer.save_pretrained(str(save_path))

    training_state["status"] = "completed"
    training_state["progress"] = 100
    print(f"\nTraining complete! Model saved to {save_path}")

    # Save training log
    with open(LOGS_DIR / f"{dataset_id}_training.json", "w") as f:
        json.dump(training_state, f, indent=2, default=str)


@app.get("/api/training/status")
async def training_status():
    return training_state


@app.post("/api/training/stop")
async def stop_training():
    if training_state["status"] != "training":
        raise HTTPException(400, "No training in progress")
    training_state["status"] = "idle"
    training_state["error"] = "Stopped by user"
    return {"success": True}


# ──────────────────────────────────────────────────────────────────────
# Chat / Inference
# ──────────────────────────────────────────────────────────────────────

@app.post("/api/model/load")
async def load_model(
    model_path: str = Form(""),
    base_model: str = Form("Qwen/Qwen2.5-Coder-1.5B-Instruct"),
):
    # If already loaded with the same adapter, skip
    if model_state["loaded"] and not model_state["loading"]:
        if model_path and model_state.get("adapter_name") == Path(model_path).name:
            return {"success": True, "message": "Model already loaded"}
        if not model_path and not model_state.get("adapter_name"):
            return {"success": True, "message": "Model already loaded"}

    if model_state["loading"]:
        raise HTTPException(409, "Model is already loading")

    model_state["loading"] = True

    def do_load():
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel

            tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

            if model_path and Path(model_path).exists():
                # Load base + LoRA adapter
                base = AutoModelForCausalLM.from_pretrained(
                    base_model, quantization_config=bnb_config,
                    device_map="auto", dtype=torch.bfloat16,
                )
                model = PeftModel.from_pretrained(base, model_path)
                model_state["model_name"] = f"{base_model} + {Path(model_path).name}"
                model_state["adapter_name"] = Path(model_path).name
            else:
                # Load base model only
                model = AutoModelForCausalLM.from_pretrained(
                    base_model, quantization_config=bnb_config,
                    device_map="auto", dtype=torch.bfloat16,
                )
                model_state["model_name"] = base_model
                model_state["adapter_name"] = ""

            model.eval()
            model_state["model"] = model
            model_state["tokenizer"] = tokenizer
            model_state["loaded"] = True
            model_state["loading"] = False
            print(f"Model loaded: {model_state['model_name']}")
        except Exception as e:
            model_state["loading"] = False
            model_state["loaded"] = False
            traceback.print_exc()
            raise

    t = threading.Thread(target=do_load, daemon=True)
    t.start()

    return {"success": True, "message": "Model loading started"}


@app.get("/api/model/status")
async def model_status():
    # Check for available LoRA adapters
    adapters = []
    for d in MODELS_DIR.iterdir():
        if d.is_dir() and (d / "adapter_config.json").exists():
            adapters.append({"name": d.name, "path": str(d)})

    return {
        "loaded": model_state["loaded"],
        "loading": model_state["loading"],
        "model_name": model_state["model_name"],
        "active_adapter": model_state.get("adapter_name", ""),
        "adapters": adapters,
    }


@app.post("/api/chat")
async def chat(request: Request):
    if not model_state["loaded"]:
        raise HTTPException(400, "No model loaded. Load a model first via /api/model/load")

    body = await request.json()
    messages = body.get("messages", [])
    temperature = body.get("temperature", 0.7)
    max_tokens = body.get("max_tokens", 1024)
    stream = body.get("stream", True)

    if not messages:
        raise HTTPException(400, "No messages provided")

    model = model_state["model"]
    tokenizer = model_state["tokenizer"]

    try:
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt",
        )
        # Handle both tensor and BatchEncoding returns
        if hasattr(inputs, 'input_ids'):
            input_ids = inputs.input_ids.to(model.device)
        else:
            input_ids = inputs.to(model.device)
    except Exception:
        text = "\n".join(m.get("content", "") for m in messages)
        input_ids = tokenizer.encode(text, return_tensors="pt").to(model.device)

    if stream:
        async def generate_stream():
            from transformers import TextIteratorStreamer

            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

            gen_kwargs = {
                "input_ids": input_ids,
                "max_new_tokens": max_tokens,
                "temperature": max(temperature, 0.01),
                "do_sample": temperature > 0,
                "top_p": 0.9,
                "streamer": streamer,
            }

            t = threading.Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
            t.start()

            for text_chunk in streamer:
                data = json.dumps({"content": text_chunk, "done": False})
                yield f"data: {data}\n\n"

            yield f"data: {json.dumps({'content': '', 'done': True})}\n\n"

        return StreamingResponse(generate_stream(), media_type="text/event-stream")
    else:
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_tokens,
                temperature=max(temperature, 0.01),
                do_sample=temperature > 0,
                top_p=0.9,
            )
        response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)
        return {"content": response}


# ──────────────────────────────────────────────────────────────────────
# Protocol Stats
# ──────────────────────────────────────────────────────────────────────

@app.post("/api/protocol/encode")
async def protocol_encode(request: Request):
    body = await request.json()
    text = body.get("text", "")
    source = body.get("source", "TEXT_CORPUS")
    dest = body.get("destination", "BROADCAST")

    src_val = getattr(Source, source, Source.TEXT_CORPUS)
    dst_val = getattr(Destination, dest, Destination.BROADCAST)

    payload = text.encode("utf-8")
    pkt = KnowledgePacket(src_val, dst_val, PayloadType.RAW_UTF8, payload)
    raw = pkt.serialize()

    return {
        "packet": {
            "hex": raw.hex(),
            "hex_dump": pkt.hex_dump(max_payload=64),
            "total_bytes": len(raw),
            "header_bytes": 6,
            "payload_bytes": len(payload),
            "crc_bytes": 2,
            "efficiency": round(len(payload) / len(raw) * 100, 1),
        },
        "fields": {
            "preamble": f"0x{raw[0]:02X}",
            "source": f"0x{raw[1]:02X} ({Source(raw[1]).name})",
            "destination": f"0x{raw[2]:02X} ({Destination(raw[2]).name})",
            "type": f"0x{raw[3]:02X} ({PayloadType(raw[3]).name})",
            "length": struct.unpack_from(">H", raw, 4)[0],
            "crc": f"0x{raw[-2]:02X}{raw[-1]:02X}",
        }
    }


@app.get("/api/protocol/benchmark")
async def protocol_benchmark():
    import time as _time

    N = 10000
    payload = os.urandom(256)
    pkt = KnowledgePacket(Source.CODE_REPO, Destination.BROADCAST, PayloadType.TOKEN_IDS, payload)

    # Serialize
    start = _time.perf_counter()
    for _ in range(N):
        raw = pkt.serialize()
    ser_time = _time.perf_counter() - start

    # Deserialize
    start = _time.perf_counter()
    for _ in range(N):
        KnowledgePacket.deserialize(raw)
    deser_time = _time.perf_counter() - start

    return {
        "iterations": N,
        "payload_size": 256,
        "serialize_rate": round(N / ser_time),
        "deserialize_rate": round(N / deser_time),
        "serialize_ms": round(ser_time * 1000, 1),
        "deserialize_ms": round(deser_time * 1000, 1),
    }


@app.get("/api/protocol/benchmark-results")
async def benchmark_results():
    """Return the full multi-modal benchmark results if available."""
    results_path = Path("/tmp/qubgpu_bench/results.json")
    if results_path.exists():
        with open(results_path) as f:
            return json.load(f)
    return {"error": "No benchmark results available. Run the benchmark first."}


@app.get("/api/benchmarks/real")
async def real_benchmark_results():
    """Return the real A/B benchmark results from RTX 3090 testing."""
    for p in [
        Path("/opt/qubgpu/benchmarks/real_benchmark_results.json"),
        Path(__file__).parent.parent / "benchmarks" / "real_benchmark_results.json",
    ]:
        if p.exists():
            with open(p) as f:
                return json.load(f)
    return {"error": "No real benchmark results found."}


@app.get("/api/training/log")
async def training_log():
    """Return the training loss log for visualization."""
    # First check for direct training log
    for p in [
        Path("/opt/qubgpu/logs/large_training.json"),
        Path(__file__).parent.parent / "logs" / "large_training.json",
    ]:
        if p.exists():
            with open(p) as f:
                return json.load(f)
    # Fall back to benchmark results which contain loss logs
    for p in [
        Path("/opt/qubgpu/benchmarks/real_benchmark_results.json"),
        Path(__file__).parent.parent / "benchmarks" / "real_benchmark_results.json",
    ]:
        if p.exists():
            with open(p) as f:
                bench = json.load(f)
            # Build a training log from benchmark data
            loss_log = bench.get("loss_log_ndp", bench.get("loss_log_jsonl", []))
            if loss_log:
                return {
                    "steps": loss_log,
                    "total_steps": len(loss_log),
                    "final_loss": loss_log[-1].get("loss") if loss_log else None,
                    "training_time_sec": loss_log[-1].get("elapsed_sec") if loss_log else None,
                }
    return {"error": "No training log found.", "steps": []}


# ──────────────────────────────────────────────────────────────────────
# Neural Router (NDP v2) API
# ──────────────────────────────────────────────────────────────────────

# Lazy-init the neural router
_neural_router = None

def _get_router():
    global _neural_router
    if _neural_router is None:
        from engine.neural_router import NeuralRouter
        _neural_router = NeuralRouter(
            model=model_state.get("model"),
            tokenizer=model_state.get("tokenizer"),
            device="cuda" if torch.cuda.is_available() else "cpu",
            memory_size=100000,
        )
    return _neural_router


@app.post("/api/router/inject-text")
async def router_inject_text(request: Request):
    """Inject text knowledge via Neural Router (instant, no training)."""
    body = await request.json()
    text = body.get("text", "")
    if not text:
        raise HTTPException(400, "Missing 'text' field")

    router = _get_router()
    result = router.inject_text(text, target_layer=body.get("target_layer", 0))
    return result


@app.post("/api/router/inject-fact")
async def router_inject_fact(request: Request):
    """Inject a structured fact via ROME-style rank-1 update."""
    body = await request.json()
    subject = body.get("subject", "")
    relation = body.get("relation", "")
    obj = body.get("object", "")
    if not all([subject, relation, obj]):
        raise HTTPException(400, "Missing subject/relation/object fields")

    router = _get_router()
    result = router.inject_fact(subject, relation, obj,
                                 target_layer=body.get("target_layer", 11))
    return result


@app.post("/api/router/inject-image")
async def router_inject_image(file: UploadFile = File(...)):
    """Inject image knowledge via ViT-style patch encoding."""
    import numpy as np
    from PIL import Image
    import io

    data = await file.read()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img_array = np.array(img)

    router = _get_router()
    result = router.inject_image(img_array)
    return result


@app.post("/api/router/query")
async def router_query(request: Request):
    """Query the associative memory bank."""
    body = await request.json()
    query = body.get("query", "")
    if not query:
        raise HTTPException(400, "Missing 'query' field")

    router = _get_router()
    result = router.query_memory(query, top_k=body.get("top_k", 5))
    return result


@app.get("/api/router/stats")
async def router_stats():
    """Get Neural Router statistics."""
    router = _get_router()
    return router.get_stats()


@app.get("/api/router/benchmark")
async def router_benchmark():
    """Run Neural Router vs Training speed benchmark."""
    from engine.neural_router import TrainingComparison
    router = _get_router()
    result = TrainingComparison.benchmark_injection(router, n_samples=50)
    return result


@app.get("/api/router/ndpv2-results")
async def ndpv2_results():
    """Return the NDP v2 PoC benchmark results."""
    results_path = Path("/tmp/qubgpu_ndpv2_results.json")
    if results_path.exists():
        with open(results_path) as f:
            return json.load(f)
    return {"error": "No NDP v2 results. Run benchmarks/poc_neural_router.py first."}


# ──────────────────────────────────────────────────────────────────────
# Static Files
# ──────────────────────────────────────────────────────────────────────

@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={}, status_code=204)

app.mount("/", StaticFiles(directory="/var/www/qubgpu/html", html=True), name="static")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
