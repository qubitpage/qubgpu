"""
QubGPU Dataset Converter — JSONL → .qubgpu

Converts standard JSONL instruction/output training datasets into
NDP Knowledge Packets stored in .qubgpu container files.

Text is pre-tokenized at conversion time so the training hot path
never touches a tokenizer. Payloads are stored as int16 token IDs.
"""

import json
import struct
import random
import argparse
import os
import sys

# Add parent to path for protocol import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protocol.qubgpu import (
    KnowledgePacket,
    QubGPUFile,
    Source,
    Destination,
    PayloadType,
)


def tokens_to_payload(group_id: int, seq_num: int, token_ids: list[int]) -> bytes:
    """Pack token IDs into a TOKEN_IDS payload.

    Layout: [GROUP_ID: u16] [SEQ_NUM: u16] [TOKEN_0: i32] [TOKEN_1: i32] ...
    Uses int32 to support large vocabularies (e.g. Qwen 151K tokens).
    """
    header = struct.pack(">HH", group_id & 0xFFFF, seq_num & 0xFFFF)
    int_ids = [int(t) for t in token_ids]
    tokens = struct.pack(f">{len(int_ids)}i", *int_ids)
    return header + tokens


def payload_to_tokens(payload: bytes) -> tuple[int, int, list[int]]:
    """Unpack a TOKEN_IDS payload back to (group_id, seq_num, token_ids)."""
    group_id, seq_num = struct.unpack_from(">HH", payload, 0)
    n_tokens = (len(payload) - 4) // 4
    token_ids = list(struct.unpack_from(f">{n_tokens}i", payload, 4))
    return group_id, seq_num, token_ids


def chunk_list(lst: list, chunk_size: int) -> list[list]:
    """Split a list into chunks of at most chunk_size elements."""
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def determine_source(example: dict) -> int:
    """Determine the Source type from the dataset example."""
    category = example.get("category", "").lower()
    if category in ("code", "programming", "coding"):
        return Source.CODE_REPO
    text = example.get("instruction", "") + example.get("output", "")
    # Simple heuristic: if output contains code-like patterns
    code_indicators = ["def ", "class ", "function ", "import ", "const ", "var ", "```"]
    if any(indicator in text for indicator in code_indicators):
        return Source.CODE_REPO
    return Source.TEXT_CORPUS


def convert_jsonl_to_qubgpu(
    input_path: str,
    output_path: str,
    tokenizer_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    max_tokens_per_packet: int = 256,
    system_prompt: str = "",
    chat_template: bool = True,
) -> dict:
    """Convert a JSONL dataset to .qubgpu format.

    Each JSONL line should have 'instruction' and 'output' fields.
    Optionally: 'system_prompt', 'category'.

    Args:
        input_path:             Path to input JSONL file
        output_path:            Path to output .qubgpu file
        tokenizer_name:         HuggingFace tokenizer name/path
        max_tokens_per_packet:  Max tokens per Knowledge Packet
        system_prompt:          Default system prompt (if not in data)
        chat_template:          Use chat template for tokenization

    Returns:
        Statistics dict with counts, sizes, timing.
    """
    from transformers import AutoTokenizer

    print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    # Read JSONL
    examples = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  Skipping line {line_num}: {e}")
                continue
            if "instruction" not in example or "output" not in example:
                print(f"  Skipping line {line_num}: missing instruction/output")
                continue
            examples.append(example)

    print(f"Loaded {len(examples)} examples from {input_path}")

    # Convert to packets
    packets = []
    total_tokens = 0
    import time
    start_time = time.time()

    for i, example in enumerate(examples):
        group_id = random.getrandbits(16)
        source = determine_source(example)

        # Build conversation for tokenization
        sys_prompt = example.get("system_prompt", system_prompt)
        instruction = example["instruction"]
        output = example["output"]

        def _ensure_int_list(result):
            """Extract plain list[int] from various tokenizer return types."""
            if isinstance(result, dict):
                return list(result.get("input_ids", []))
            if hasattr(result, 'ids'):
                return list(result.ids)
            if hasattr(result, 'input_ids'):
                return list(result.input_ids)
            return list(result)

        if chat_template and hasattr(tokenizer, "apply_chat_template"):
            messages = []
            if sys_prompt:
                messages.append({"role": "system", "content": sys_prompt})
            messages.append({"role": "user", "content": instruction})
            messages.append({"role": "assistant", "content": output})
            try:
                raw = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=False
                )
                token_ids = _ensure_int_list(raw)
            except Exception:
                text = f"{sys_prompt}\n{instruction}\n{output}" if sys_prompt else f"{instruction}\n{output}"
                token_ids = _ensure_int_list(tokenizer.encode(text))
        else:
            text = f"{sys_prompt}\n{instruction}\n{output}" if sys_prompt else f"{instruction}\n{output}"
            token_ids = _ensure_int_list(tokenizer.encode(text))

        total_tokens += len(token_ids)

        # Optional: system prompt as separate packet
        if sys_prompt and i == 0:  # Only emit system prompt once
            sys_tokens = _ensure_int_list(tokenizer.encode(sys_prompt))
            sys_payload = tokens_to_payload(0xFFFF, 0, sys_tokens)
            packets.append(
                KnowledgePacket(
                    source=Source.SYSTEM_PROMPT,
                    destination=Destination.BROADCAST,
                    type_id=PayloadType.TOKEN_IDS,
                    payload=sys_payload,
                )
            )

        # Split tokens into chunks and create packets
        chunks = chunk_list(token_ids, max_tokens_per_packet)
        for seq_num, chunk in enumerate(chunks):
            payload = tokens_to_payload(group_id, seq_num, chunk)
            packets.append(
                KnowledgePacket(
                    source=source,
                    destination=Destination.BROADCAST,
                    type_id=PayloadType.TOKEN_IDS,
                    payload=payload,
                )
            )

        if (i + 1) % 5000 == 0:
            print(f"  Converted {i + 1}/{len(examples)} examples...")

    elapsed = time.time() - start_time
    print(f"Created {len(packets)} packets in {elapsed:.2f}s")

    # Write .qubgpu file
    dataset_name = os.path.splitext(os.path.basename(input_path))[0]
    total_bytes = QubGPUFile.write(output_path, packets, dataset_name=dataset_name)

    # Compute comparison stats
    input_size = os.path.getsize(input_path)
    compression = (1 - total_bytes / input_size) * 100 if input_size > 0 else 0

    stats = {
        "examples": len(examples),
        "packets": len(packets),
        "total_tokens": total_tokens,
        "avg_tokens_per_example": total_tokens / max(len(examples), 1),
        "avg_packets_per_example": len(packets) / max(len(examples), 1),
        "input_size_bytes": input_size,
        "output_size_bytes": total_bytes,
        "compression_pct": compression,
        "conversion_time_sec": elapsed,
        "packets_per_sec": len(packets) / max(elapsed, 0.001),
    }

    print(f"\n{'='*50}")
    print(f"Conversion complete: {input_path} → {output_path}")
    print(f"  Examples:      {stats['examples']:,}")
    print(f"  Packets:       {stats['packets']:,}")
    print(f"  Total tokens:  {stats['total_tokens']:,}")
    print(f"  Input size:    {stats['input_size_bytes']:,} bytes")
    print(f"  Output size:   {stats['output_size_bytes']:,} bytes")
    print(f"  Compression:   {stats['compression_pct']:.1f}%")
    print(f"  Throughput:    {stats['packets_per_sec']:,.0f} packets/sec")
    print(f"{'='*50}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Convert JSONL dataset to QubGPU .qubgpu format"
    )
    parser.add_argument("input", help="Input JSONL file path")
    parser.add_argument("output", help="Output .qubgpu file path")
    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen2.5-Coder-7B-Instruct",
        help="HuggingFace tokenizer name/path",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max tokens per Knowledge Packet",
    )
    parser.add_argument(
        "--system-prompt",
        default="",
        help="Default system prompt",
    )
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Don't use chat template for tokenization",
    )
    args = parser.parse_args()

    convert_jsonl_to_qubgpu(
        input_path=args.input,
        output_path=args.output,
        tokenizer_name=args.tokenizer,
        max_tokens_per_packet=args.max_tokens,
        system_prompt=args.system_prompt,
        chat_template=not args.no_chat_template,
    )


if __name__ == "__main__":
    main()
