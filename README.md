# QubGPU — Neural Datagram Protocol (NDP)

**A binary packet format for zero-copy GPU-accelerated AI training**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![Tested on RTX 3090](https://img.shields.io/badge/GPU-RTX%203090-76b900.svg)](https://nvidia.com)

---

## What is NDP?

The Neural Datagram Protocol (NDP) eliminates software layer overhead in AI model training by pre-tokenizing data into a GPU-aligned binary format. Instead of parsing JSON and running tokenizers on every batch, NDP stores pre-tokenized data in `.qubgpu` binary containers that can be memory-mapped and fed directly to the GPU.

```
TRADITIONAL:  Disk (JSONL) → json.loads → tokenizer.encode → torch.tensor → GPU
NDP:          Disk (.qubgpu, mmap'd) → struct.unpack → GPU tensor  (3 steps vs 6)
```

## Real Benchmark Results (RTX 3090)

Tested on 1,108 real training examples from a production Laravel codebase, training Qwen2.5-Coder-1.5B:

| Metric | Traditional | NDP | NDP+CRC-Drop |
|--------|------------|-----|---------------|
| Data loading | 578 samples/sec | **2,719 samples/sec** | 2,719 samples/sec |
| Loading speedup | 1.0× | **4.7×** | 4.7× |
| Training time | 136.1s | 132.0s | 130.5s |
| Model quality | 0.650 | 0.681 | **0.819** |

The CRC-Drop mechanism (5% packet drop rate) acts as natural data augmentation, improving model quality beyond even the base model (0.778).

## Quick Start

### Install

```bash
git clone https://github.com/qubitpage/qubgpu.git
cd qubgpu
pip install -r requirements.txt
```

### Convert your data

```bash
# Your data: JSONL with "instruction" and "output" fields
python training/convert.py \
  data/my_dataset.jsonl \
  data/my_dataset.qubgpu \
  --tokenizer Qwen/Qwen2.5-Coder-1.5B
```

### Train with NDP

```python
from training.dataloader import QubGPUDataset
from torch.utils.data import DataLoader

dataset = QubGPUDataset("data/my_dataset.qubgpu", max_length=256)
loader = DataLoader(dataset, batch_size=4, pin_memory=True)

for batch in loader:
    input_ids = batch["input_ids"].cuda()
    # ... your training loop
```

### Run the A/B Benchmark

```bash
python training/real_ab_benchmark.py
```

## Protocol Format

```
┌──────┬──────┬──────┬──────┬────────┬──────────────┬────────┐
│ 0xAA │ SRC  │ DST  │ TYP  │ LEN    │  PAYLOAD     │ CRC-16 │
│ 1B   │ 1B   │ 1B   │ 1B   │ 2B BE  │  variable    │ 2B BE  │
└──────┴──────┴──────┴──────┴────────┴──────────────┴────────┘
Fixed overhead: 8 bytes per packet
Token storage: int32 big-endian (supports 150K+ vocabularies)
Integrity: CRC-16/CCITT with drop semantics (corrupted → skip)
```

## Project Structure

```
qubgpu/
├── protocol/          # Core binary protocol
│   ├── qubgpu.py      # KnowledgePacket, QubGPUFile, CRC-16
│   └── ndp_v2.py      # 5-layer protocol stack (NDP v2)
├── training/          # Training pipeline
│   ├── convert.py     # JSONL → .qubgpu converter
│   ├── dataloader.py  # Zero-copy mmap PyTorch Dataset
│   ├── real_ab_benchmark.py  # Full A/B benchmark
│   └── collect_real_data.py  # Auto-extract training data from codebases
├── engine/            # Neural Router engine
│   └── neural_router.py
├── api/               # FastAPI backend (22+ endpoints)
│   └── server.py
├── web/               # Web dashboard SPA
│   ├── index.html     # Main dashboard
│   └── whitepaper.html
├── benchmarks/        # Benchmark results & scripts
│   ├── real_benchmark_results.json
│   ├── full_benchmark.py
│   └── poc_neural_router.py
└── tests/             # Protocol test suite
    └── test_protocol.py
```

## Technologies

- **GPU**: NVIDIA CUDA (tested on RTX 3090, Ampere architecture)
- **Framework**: PyTorch 2.5+, HuggingFace Transformers 5.x
- **Fine-tuning**: PEFT/LoRA, BitsAndBytes 4-bit quantization
- **Model**: Any HuggingFace model (tested with Qwen2.5-Coder-1.5B)
- **Backend**: FastAPI, Uvicorn
- **Protocol**: Custom binary with CRC-16/CCITT, memory-mapped I/O

## How It Works

1. **convert.py** tokenizes your JSONL data once using the model's chat template, encodes tokens as int32 big-endian, wraps them in NDP packets with CRC-16 checksums, and writes a `.qubgpu` container file.

2. **dataloader.py** memory-maps the `.qubgpu` file (no copy), builds an index of packet offsets at init, and `__getitem__` extracts tokens via `struct.unpack` — no tokenizer, no JSON parsing.

3. **CRC-Drop**: Packets failing CRC validation are silently dropped (like UDP). Setting a 5% artificial corruption rate acts as regularization, improving generalization.

## Testing

```bash
# Run protocol tests (42 tests)
python tests/test_protocol.py

# Run Neural Router PoC (9 tests)
python benchmarks/poc_neural_router.py

# Run full A/B benchmark on GPU
python training/real_ab_benchmark.py
```

## Web Dashboard

The web dashboard provides a UI for dataset upload, training management, live benchmarks, and chat inference. Deploy with:

```bash
python api/server.py
# Opens at http://localhost:8080
```

## Whitepaper

Read the full whitepaper at [qubgpu.qubitpage.com/whitepaper.html](https://qubgpu.qubitpage.com/whitepaper.html)

## License

MIT License — see [LICENSE](LICENSE) for details.

## Authors

QubitPage Research Division — [qubitpage.com](https://qubitpage.com)
