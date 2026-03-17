# QubGPU — Neural Datagram Protocol (NDP)

**Route AI training data like network packets. Zero-copy. GPU-direct. 14.8× faster loading.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![Tested on RTX 3090](https://img.shields.io/badge/GPU-RTX%203090-76b900.svg)](https://nvidia.com)
[![Live Demo](https://img.shields.io/badge/Demo-qubgpu.qubitpage.com-blue.svg)](https://qubgpu.qubitpage.com)

---

## The Idea

Training AI models wastes GPU cycles on data plumbing: JSON parsing, tokenization, tensor conversion — 6 software layers just to feed data to the GPU. Physical network routers move packets at line speed using binary headers and CRC checksums. **What if we applied router protocol design to AI data pipelines?**

We built NDP and tested it. It works.

```
TRADITIONAL:  Disk (JSON) → json.loads → tokenizer.encode → pad/truncate → torch.tensor → .cuda() → GPU
NDP:          Disk (.qubgpu, mmap) → struct.unpack header → GPU tensor  (3 layers, not 6)
```

## Real Benchmark Results (RTX 3090, 585K Examples, 954MB)

Trained Qwen2.5-Coder-1.5B on 585,487 real coding examples (CodeFeedback + Magicoder + Alpaca), 2,000 LoRA steps:

| Metric | Traditional JSONL | NDP Zero-Copy | NDP + CRC-Drop 5% |
|--------|------------------|---------------|-------------------|
| **Data Loading** | 198 samples/sec | **2,938 samples/sec** | 2,938 samples/sec |
| **Loading Speedup** | 1.0× | **14.8×** | 14.8× |
| **Token Throughput** | 101K tokens/sec | 212K tokens/sec | **1.5M tokens/sec** |
| **Training Loss** | — | 0.6888 | **0.6888** |
| **Model Quality** | — | 0.875 | **0.875** |
| **Training Time** | — | 21.7 min | 21.7 min |

The CRC-Drop mechanism (5% packet drop rate → corrupted packets silently dropped like UDP) acts as natural data augmentation, similar to dropout regularization.

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/qubitpage/qubgpu.git
cd qubgpu
pip install -r requirements.txt
```

### 2. Convert Your Data

```bash
# Your JSONL data with "instruction" and "output" fields
python training/convert.py \
  data/my_dataset.jsonl \
  data/my_dataset.qubgpu \
  --tokenizer Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --max-tokens 512
```

### 3. Train with NDP

```python
from training.dataloader import QubGPUDataset
from torch.utils.data import DataLoader

dataset = QubGPUDataset(
    "data/my_dataset.qubgpu",
    max_seq_length=512,
    pad_token_id=0,
    crc_drop_rate=0.05,  # Enable CRC-Drop augmentation
)
loader = DataLoader(dataset, batch_size=2, pin_memory=True)

for batch in loader:
    input_ids = batch["input_ids"].cuda()
    labels = batch["labels"].cuda()
    # ... your training loop
```

### 4. Run the Platform (Web Dashboard + API)

```bash
# Start the full platform with chat, training UI, and benchmarks
python -m uvicorn api.server:app --host 0.0.0.0 --port 8080

# Open http://localhost:8080 in your browser
```

### 5. Download Large Datasets (Optional)

```bash
# Download 585K coding examples from HuggingFace (954MB JSONL)
python training/download_datasets.py

# Convert to NDP binary format
python training/convert.py \
  datasets/large_coding_dataset.jsonl \
  datasets/large_coding_dataset.qubgpu \
  --tokenizer Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --max-tokens 512
```

## Deploy on Any Server (GPU Required)

```bash
# 1. Clone the repo
git clone https://github.com/qubitpage/qubgpu.git && cd qubgpu

# 2. Install dependencies (requires Python 3.10+, CUDA)
pip install -r requirements.txt

# 3. Create directories
mkdir -p models datasets logs

# 4. Start the server
python -m uvicorn api.server:app --host 0.0.0.0 --port 8080

# 5. Visit http://YOUR_SERVER:8080
# - Upload datasets or download from HuggingFace
# - Train models with live progress monitoring
# - Chat with your fine-tuned model
# - View benchmark results
```

## Protocol Format

Like Ethernet frames but for neural data:

```
┌──────┬──────┬──────┬──────┬────────┬──────────────┬────────┐
│ 0xAA │ SRC  │ DST  │ TYP  │ LEN    │  PAYLOAD     │ CRC-16 │
│ 1B   │ 1B   │ 1B   │ 1B   │ 2B BE  │  variable    │ 2B BE  │
└──────┴──────┴──────┴──────┴────────┴──────────────┴────────┘

SRC:  Source type (TEXT_CORPUS=0x01, CODE_REPO=0x02, GRADIENT=0x05, ...)
DST:  Target neural layer (EMBEDDING=0x01, ATTENTION=0x02, FFN=0x03, LORA=0x05, ...)
TYP:  Payload encoding (TOKEN_IDS=0x01, FLOAT16=0x03, BFLOAT16=0x06, ...)
CRC:  CRC-16/CCITT — corrupted packets are silently dropped (like UDP)
```

Fixed overhead: **8 bytes per packet**. Token storage: **int32 big-endian** (supports 150K+ vocabularies).

## Project Structure

```
qubgpu/
├── protocol/               # Core binary protocol
│   ├── qubgpu.py            # KnowledgePacket, QubGPUFile, CRC-16
│   └── ndp_v2.py            # 5-layer protocol stack (NDP v2)
├── training/               # Training pipeline
│   ├── convert.py           # JSONL → .qubgpu converter
│   ├── dataloader.py        # Zero-copy mmap PyTorch Dataset
│   ├── download_datasets.py # HuggingFace dataset downloader
│   ├── real_ab_benchmark.py # Full A/B benchmark
│   └── collect_real_data.py # Extract training data from codebases
├── engine/                 # Neural Router engine
│   └── neural_router.py    # Direct weight injection (Hopfield, ROME)
├── api/                    # FastAPI backend (22+ endpoints)
│   └── server.py           # Full platform server
├── web/                    # Web dashboard SPA
│   ├── index.html           # 9-page dashboard (benchmarks, training, chat, ...)
│   └── whitepaper.html
├── benchmarks/             # Benchmark suite
│   ├── real_benchmark_results.json
│   └── full_benchmark.py
├── tests/                  # Protocol test suite (42 tests)
│   └── test_protocol.py
├── requirements.txt
└── NDP_WHITEPAPER.md       # Full technical whitepaper
```

## Testing

```bash
python tests/test_protocol.py         # 42 protocol tests
python benchmarks/poc_neural_router.py # 9 Neural Router tests
python training/real_ab_benchmark.py   # Full A/B benchmark on GPU
```

## Live Demo

Try it now: **[qubgpu.qubitpage.com](https://qubgpu.qubitpage.com)**

- Chat with the trained model
- View real RTX 3090 benchmark results
- Explore the NDP protocol
- Read the whitepaper

## Whitepaper

Full technical paper: [NDP Whitepaper](https://qubgpu.qubitpage.com/whitepaper.html)

## License

MIT License — see [LICENSE](LICENSE) for details.

## Authors

QubitPage Research — [qubitpage.com](https://qubitpage.com)
