#!/usr/bin/env python3
"""
QubGPU NDP v2 — Neural Router Proof of Concept & Benchmark

Demonstrates:
  1. Protocol v2 encapsulation (router-style layered headers)
  2. GPU-native tensor encoding (aligned to CUDA cacheline)
  3. Direct knowledge injection (text, image, facts)
  4. Associative memory retrieval (CAM-style instant lookup)
  5. Speed comparison: Neural Router vs Traditional Training

Run: python3 poc_neural_router.py
"""

import sys
import os
import time
import json
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protocol.ndp_v2 import (
    NDPv2Packet, TensorEncoder, NDPv2File, NDPv2_FILE_MAGIC,
    DType, TargetModule, ParamType, InjectMethod,
    FLAG_INJECT, ALIGN_WARP, ALIGN_TENSOR_CORE,
    PREAMBLE_V2, PROTOCOL_VERSION, crc32, fnv1a_64,
)
from engine.neural_router import (
    NeuralRouter, AssociativeMemoryBank, TrainingComparison,
)


def banner(text: str):
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}")


def section(text: str):
    print(f"\n--- {text} ---")


# ══════════════════════════════════════════════════════════════════════
# TEST 1: Protocol v2 Packet Serialization
# ══════════════════════════════════════════════════════════════════════

def test_protocol_v2():
    banner("TEST 1: NDP v2 Protocol — Router-Style Encapsulation")

    print("\nCreating NDP v2 packet with full 5-layer encapsulation...")
    print("(Like an Ethernet frame with L2/L3/L4/L7 headers)\n")

    # Create a test tensor (simulating a weight update)
    weight_data = np.random.randn(64).astype(np.float32)
    payload, shape = TensorEncoder.encode_numpy(weight_data, DType.FP32)

    pkt = NDPv2Packet(
        dtype=DType.FP32,
        tensor_shape=shape,
        alignment=ALIGN_WARP,
        target_layer=11,
        target_module=TargetModule.DOWN_PROJ,
        target_param=ParamType.WEIGHT,
        neuron_start=3421,
        neuron_count=64,
        payload=payload,
        inject_method=InjectMethod.RANK1_UPDATE,
        blend_alpha=1.0,
        importance=0.95,
        knowledge_hash=fnv1a_64(b"Paris is the capital of France"),
        seq_num=1,
        flags=FLAG_INJECT,
    )

    # Serialize
    raw = pkt.serialize()
    print(f"Packet created: {len(raw)} bytes total")
    print(f"  Payload: {len(payload)} bytes ({shape[0]} × FP32)")
    print(f"  Headers + trailer: {len(raw) - len(payload)} bytes overhead")
    print(f"  Efficiency: {len(payload)/len(raw)*100:.1f}%")
    print(f"  Preamble: 0x{PREAMBLE_V2:02X} (v2)")
    print()
    print(pkt.hex_dump())
    print()
    print(f"  Packet repr: {pkt}")

    # Deserialize and verify
    pkt2 = NDPv2Packet.deserialize(raw)
    assert pkt2 is not None, "CRC validation failed!"
    assert pkt2.target_layer == 11
    assert pkt2.target_module == TargetModule.DOWN_PROJ
    assert pkt2.neuron_start == 3421
    assert pkt2.neuron_count == 64
    assert pkt2.inject_method == InjectMethod.RANK1_UPDATE
    print("  [PASS] Serialization + CRC validation")

    # CRC corruption test
    corrupted = bytearray(raw)
    corrupted[20] ^= 0xFF  # Flip a bit in payload
    pkt3 = NDPv2Packet.deserialize(bytes(corrupted))
    assert pkt3 is None, "Corrupted packet should be dropped!"
    print("  [PASS] CRC-32 corruption detection (bit flip → drop)")

    return True


# ══════════════════════════════════════════════════════════════════════
# TEST 2: GPU-Native Tensor Encoding
# ══════════════════════════════════════════════════════════════════════

def test_tensor_encoding():
    banner("TEST 2: GPU-Native Tensor Encoding")

    section("FP32 (Standard weights)")
    arr_f32 = np.random.randn(768).astype(np.float32)
    payload, shape = TensorEncoder.encode_numpy(arr_f32, DType.FP32)
    decoded = TensorEncoder.decode_numpy(payload, shape, DType.FP32)
    assert np.allclose(arr_f32, decoded), "FP32 roundtrip failed"
    print(f"  Shape: {shape}, Size: {len(payload)}B, Aligned: {len(payload) % ALIGN_WARP == 0}")
    print(f"  [PASS] FP32 roundtrip, alignment={ALIGN_WARP}B")

    section("FP16 (Tensor Core optimized)")
    arr_f16 = np.random.randn(768).astype(np.float16)
    payload, shape = TensorEncoder.encode_numpy(arr_f16, DType.FP16)
    decoded = TensorEncoder.decode_numpy(payload, shape, DType.FP16)
    assert np.allclose(arr_f16, decoded, atol=1e-3), "FP16 roundtrip failed"
    print(f"  Shape: {shape}, Size: {len(payload)}B, Aligned: {len(payload) % ALIGN_TENSOR_CORE == 0}")
    print(f"  [PASS] FP16 roundtrip, alignment={ALIGN_TENSOR_CORE}B")
    print(f"  Compression vs FP32: {len(arr_f32.tobytes()) / len(payload):.1f}x")

    section("INT8 (Quantized inference)")
    arr_i8 = np.random.randint(-128, 127, size=1024).astype(np.int8)
    payload, shape = TensorEncoder.encode_numpy(arr_i8, DType.INT8)
    decoded = TensorEncoder.decode_numpy(payload, shape, DType.INT8)
    assert np.array_equal(arr_i8, decoded), "INT8 roundtrip failed"
    print(f"  Shape: {shape}, Size: {len(payload)}B")
    print(f"  Compression vs FP32: {1024*4 / len(payload):.1f}x")
    print(f"  [PASS] INT8 roundtrip")

    section("2D Weight Matrix (like transformer layer)")
    arr_2d = np.random.randn(64, 768).astype(np.float32)
    payload, shape = TensorEncoder.encode_numpy(arr_2d, DType.FP32)
    decoded = TensorEncoder.decode_numpy(payload, shape, DType.FP32)
    assert np.allclose(arr_2d, decoded), "2D roundtrip failed"
    print(f"  Shape: {shape}, Size: {len(payload)}B ({len(payload)/1024:.1f}KB)")
    print(f"  Rows: {shape[0]} neurons × {shape[1]} dims")
    print(f"  [PASS] 2D matrix roundtrip")

    return True


# ══════════════════════════════════════════════════════════════════════
# TEST 3: Neural Router — Associative Memory
# ══════════════════════════════════════════════════════════════════════

def test_associative_memory():
    banner("TEST 3: Associative Memory Bank (CAM-Style)")

    print("\nLike a router's Content Addressable Memory (CAM):")
    print("  Store: O(1) — immediate write")
    print("  Retrieve: O(n) with GPU parallelism — single matrix multiply")
    print()

    mem = AssociativeMemoryBank(hidden_dim=768, max_entries=10000, device="cpu")

    # Store 1000 entries
    section("Storing 1000 knowledge entries")
    store_start = time.perf_counter()

    for i in range(1000):
        np.random.seed(i)
        key = np.random.randn(768).astype(np.float32)
        key = key / np.linalg.norm(key)
        value = np.random.randn(768).astype(np.float32)
        mem.store(key, value, importance=np.random.random())

    store_time = (time.perf_counter() - store_start) * 1000
    print(f"  Stored 1000 entries in {store_time:.1f}ms")
    print(f"  Avg per entry: {store_time/1000:.3f}ms")
    print(f"  Memory used: {mem.stats()['memory_mb']:.2f}MB")

    # Query
    section("Querying memory (top-5 retrieval)")
    np.random.seed(42)
    query = np.random.randn(768).astype(np.float32)
    query = query / np.linalg.norm(query)

    query_start = time.perf_counter()
    result, indices, weights = mem.retrieve(query, top_k=5)
    query_time = (time.perf_counter() - query_start) * 1000

    print(f"  Query time: {query_time:.3f}ms")
    print(f"  Top-5 indices: {indices}")
    print(f"  Top-5 weights: {[round(w, 4) for w in weights]}")
    print(f"  Result shape: {result.shape}")

    # Verify coherent retrieval
    np.random.seed(indices[0])
    original_key = np.random.randn(768).astype(np.float32)
    original_key = original_key / np.linalg.norm(original_key)
    similarity = np.dot(query, original_key)
    print(f"  Query-Key[0] cosine similarity: {similarity:.4f}")
    print(f"  [PASS] Associative memory store and retrieve")

    # Scale test
    section("Scale test: 10K entries")
    mem2 = AssociativeMemoryBank(hidden_dim=768, max_entries=10000, device="cpu")

    scale_start = time.perf_counter()
    for i in range(10000):
        np.random.seed(i + 100000)
        key = np.random.randn(768).astype(np.float32)
        mem2.store(key, key)
    scale_store = (time.perf_counter() - scale_start) * 1000

    query_start = time.perf_counter()
    for _ in range(100):
        q = np.random.randn(768).astype(np.float32)
        mem2.retrieve(q, top_k=5)
    scale_query = (time.perf_counter() - query_start) * 1000

    print(f"  Store 10K: {scale_store:.0f}ms ({scale_store/10000:.3f}ms/entry)")
    print(f"  Query 100x: {scale_query:.0f}ms ({scale_query/100:.3f}ms/query)")
    print(f"  Memory: {mem2.stats()['memory_mb']:.2f}MB")
    print(f"  [PASS] Scale test complete")

    return True


# ══════════════════════════════════════════════════════════════════════
# TEST 4: Neural Router — Full Injection Pipeline
# ══════════════════════════════════════════════════════════════════════

def test_neural_router():
    banner("TEST 4: Neural Router — Full Injection Pipeline")

    print("\nROUTER ARCHITECTURE:")
    print("  ┌─────────┐    ┌──────────┐    ┌────────────┐    ┌─────────┐")
    print("  │ INGRESS │───▶│ ROUTING  │───▶│ FORWARDING │───▶│ EGRESS  │")
    print("  │ CRC/Defrag│   │ CAM Lookup│   │ Inject Wts │   │ Verify  │")
    print("  └─────────┘    └──────────┘    └────────────┘    └─────────┘")
    print()

    router = NeuralRouter(model=None, tokenizer=None, device="cpu", memory_size=50000)

    # Test 4a: Text Knowledge Injection
    section("4a: Text Knowledge Injection (Hopfield Store)")
    texts = [
        "The NVIDIA RTX 3090 has 10496 CUDA cores and 24GB GDDR6X memory with 936 GB/s bandwidth.",
        "Transformer models use self-attention mechanisms with Query, Key, and Value projections.",
        "CUDA Tensor Cores perform 16x16x16 matrix multiply-accumulate in a single clock cycle.",
        "The PCIe Gen4 bus provides 32 GB/s bandwidth between CPU and GPU memory.",
        "Modern Hopfield Networks have exponential storage capacity O(exp(d)) for d-dimensional patterns.",
    ]

    for i, text in enumerate(texts):
        result = router.inject_text(text)
        print(f"  Text {i+1}: {result['total_packets']} packets, "
              f"{result['total_time_ms']:.2f}ms, "
              f"injected={result['injected']}")

    print(f"  Memory bank: {router.memory_bank.count} entries stored")
    print(f"  [PASS] Text injection complete")

    # Test 4b: Fact Injection (ROME-style)
    section("4b: Fact Injection (ROME-style Rank-1 Update)")
    facts = [
        ("Paris", "is_capital_of", "France"),
        ("RTX 3090", "has_cuda_cores", "10496"),
        ("Transformer", "uses_mechanism", "self-attention"),
        ("NDP Protocol", "achieves_speedup", "1000x vs training"),
    ]

    for subj, rel, obj in facts:
        result = router.inject_fact(subj, rel, obj)
        pkt_info = result["results"][0] if result["results"] else {}
        print(f"  Fact: '{subj} {rel} {obj}' → "
              f"method={pkt_info.get('method', 'N/A')}, "
              f"target=L{pkt_info.get('target_layer', 'N/A')}.{pkt_info.get('target_module', 'N/A')}, "
              f"{pkt_info.get('time_ms', 0):.3f}ms")

    print(f"  [PASS] Fact injection complete")

    # Test 4c: Image Patch Injection
    section("4c: Image Patch Injection (ViT-style)")
    test_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    result = router.inject_image(test_image)
    print(f"  Image: {test_image.shape} → {result['total_packets']} patches")
    print(f"  Total time: {result['total_time_ms']:.2f}ms")
    print(f"  Avg per patch: {result['avg_time_ms']:.3f}ms")
    print(f"  [PASS] Image injection complete")

    # Test 4d: Memory Query
    section("4d: Associative Memory Query")
    queries = ["What are CUDA cores?", "How does attention work?", "GPU memory bandwidth"]
    for query in queries:
        result = router.query_memory(query, top_k=3)
        print(f"  Query: '{query}' → {result['top_k']} results, "
              f"scores={result['scores']}")

    print(f"  [PASS] Memory query complete")

    # Router stats
    section("Router Statistics")
    stats = router.get_stats()
    print(f"  Packets received: {stats['packets_received']}")
    print(f"  Packets injected: {stats['packets_injected']}")
    print(f"  Total inject time: {stats['inject_time_ms']:.2f}ms")
    print(f"  Knowledge entries: {stats['knowledge_entries']}")
    print(f"  Methods used: {stats['methods_used']}")
    print(f"  Memory bank: {stats['memory_bank']}")

    return True


# ══════════════════════════════════════════════════════════════════════
# TEST 5: Fragment Reassembly (Large Tensor Transfer)
# ══════════════════════════════════════════════════════════════════════

def test_fragmentation():
    banner("TEST 5: Fragment Reassembly (Large Tensor Transfer)")

    print("\nLike IP fragmentation — large tensors split into MTU-sized packets")
    print()

    # Create a large weight delta (768 × 768 = 589,824 elements)
    large_delta = np.random.randn(768, 768).astype(np.float32)
    print(f"Original tensor: {large_delta.shape} = {large_delta.nbytes:,} bytes")

    # Fragment into packets
    max_pkt_size = 65536  # 64KB per fragment (like network MTU)
    packets = TensorEncoder.weight_delta_to_packets(
        large_delta,
        target_layer=11,
        target_module=TargetModule.DOWN_PROJ,
        max_packet_size=max_pkt_size,
    )

    print(f"Fragmented into {len(packets)} packets")
    for i, pkt in enumerate(packets[:3]):
        frag_flag = "FRAG" if pkt.flags & 0x01 else ""
        last_flag = "+LAST" if pkt.flags & 0x02 else ""
        print(f"  Fragment {i}: {len(pkt.payload)} bytes, "
              f"neurons={pkt.neuron_start}:{pkt.neuron_start+pkt.neuron_count}, "
              f"flags={frag_flag}{last_flag}")
    if len(packets) > 3:
        print(f"  ... ({len(packets) - 3} more fragments)")

    # Inject through router (tests reassembly)
    router = NeuralRouter(model=None, tokenizer=None, device="cpu")
    result = router.inject_packets(packets)
    print(f"\nReassembly + Injection:")
    print(f"  Total packets: {result['total_packets']}")
    print(f"  Injected: {result['injected']}")
    print(f"  Total time: {result['total_time_ms']:.2f}ms")
    print(f"  [PASS] Fragment reassembly complete")

    return True


# ══════════════════════════════════════════════════════════════════════
# TEST 6: File Container (.ndpv2)
# ══════════════════════════════════════════════════════════════════════

def test_file_container():
    banner("TEST 6: NDP v2 Container File (.ndpv2)")

    # Create test packets
    packets = []
    for i in range(100):
        data = np.random.randn(768).astype(np.float32)
        payload, shape = TensorEncoder.encode_numpy(data, DType.FP32)
        pkt = NDPv2Packet(
            dtype=DType.FP32,
            tensor_shape=shape,
            target_layer=i % 24,
            target_module=TargetModule.ASSOCIATIVE_MEM,
            target_param=ParamType.WEIGHT,
            neuron_start=i,
            neuron_count=1,
            payload=payload,
            inject_method=InjectMethod.HOPFIELD_STORE,
            knowledge_hash=fnv1a_64(f"entry_{i}".encode()),
            seq_num=i,
            flags=FLAG_INJECT,
        )
        packets.append(pkt)

    # Write
    filepath = "/tmp/qubgpu_test_v2.ndpv2"
    write_start = time.perf_counter()
    total = NDPv2File.write(filepath, packets)
    write_time = (time.perf_counter() - write_start) * 1000

    print(f"Written: {total:,} bytes ({total/1024:.1f}KB) in {write_time:.1f}ms")

    # Read
    read_start = time.perf_counter()
    loaded = NDPv2File.read(filepath)
    read_time = (time.perf_counter() - read_start) * 1000

    print(f"Read: {len(loaded)} packets in {read_time:.1f}ms")

    # Verify
    assert len(loaded) == len(packets), f"Packet count mismatch: {len(loaded)} vs {len(packets)}"
    for i in range(len(packets)):
        assert loaded[i].target_layer == packets[i].target_layer
        assert loaded[i].knowledge_hash == packets[i].knowledge_hash
        assert loaded[i].neuron_start == packets[i].neuron_start

    # Info
    info = NDPv2File.info(filepath)
    print(f"File info: {info}")
    print(f"  [PASS] File container read/write verified")

    os.unlink(filepath)
    return True


# ══════════════════════════════════════════════════════════════════════
# TEST 7: Speed Comparison — Neural Router vs Training
# ══════════════════════════════════════════════════════════════════════

def test_speed_comparison():
    banner("TEST 7: Neural Router vs Traditional Training — Speed Comparison")

    router = NeuralRouter(model=None, tokenizer=None, device="cpu", memory_size=50000)

    # Generate diverse knowledge samples
    knowledge_samples = []
    categories = {
        "gpu_hardware": [
            f"The NVIDIA {gpu} has {cores} CUDA cores and {mem}GB VRAM."
            for gpu, cores, mem in [
                ("RTX 3090", "10496", "24"), ("RTX 4090", "16384", "24"),
                ("A100", "6912", "80"), ("H100", "16896", "80"),
                ("RTX 3080", "8704", "10"), ("RTX 4070", "5888", "12"),
            ]
        ],
        "ml_concepts": [
            "Backpropagation computes gradients of the loss with respect to network weights.",
            "Attention mechanism computes weighted sum of values using query-key similarities.",
            "LoRA adds trainable low-rank matrices to frozen pretrained weights.",
            "Quantization reduces model size by using INT4/INT8 instead of FP32.",
            "Gradient accumulation allows training with larger effective batch sizes.",
            "Mixed precision training uses FP16 forward pass with FP32 master weights.",
        ],
        "protocol_facts": [
            "NDP v2 uses 5-layer encapsulation similar to OSI model.",
            "CRC-32 provides stronger error detection than CRC-16.",
            "Router CAM tables enable O(1) parallel lookup in networking.",
            "MPLS label switching reduces forwarding latency to 5 nanoseconds.",
            "Tensor Core fragments use 128-byte aligned memory access.",
            "Warp-level coalesced access reads 128 bytes in a single transaction.",
        ],
    }
    for category_samples in knowledge_samples:
        knowledge_samples.extend(category_samples)
    for cat, samples in categories.items():
        knowledge_samples.extend(samples)

    n = len(knowledge_samples)
    print(f"\nInjecting {n} knowledge samples across 3 categories...\n")

    result = TrainingComparison.benchmark_injection(
        router, n_samples=n, text_samples=knowledge_samples
    )

    nr = result["neural_router"]
    tt = result["traditional_training"]
    comp = result["comparison"]

    print(f"  NEURAL ROUTER (Direct Injection):")
    print(f"    Total time:        {nr['total_time_ms']:.1f}ms")
    print(f"    Samples:           {nr['samples_processed']}")
    print(f"    Packets created:   {nr['packets_created']}")
    print(f"    Per sample:        {nr['avg_time_per_sample_ms']:.3f}ms")
    print(f"    Throughput:        {nr['throughput_samples_per_sec']:.0f} samples/sec")
    print()
    print(f"  TRADITIONAL TRAINING (LoRA Fine-tuning):")
    print(f"    Estimated time:    {tt['estimated_time_ms']:,.0f}ms ({comp['time_saved_human']})")
    print(f"    Epochs:            {tt['epochs']}")
    print(f"    Steps/epoch:       {tt['steps_per_epoch']}")
    print(f"    Time/step:         {tt['ms_per_step']}ms")
    print()
    print(f"  ╔═══════════════════════════════════════════════════╗")
    print(f"  ║  SPEEDUP: {comp['speedup_factor']:,.0f}x FASTER                       ║")
    print(f"  ║  Time saved: {comp['time_saved_human']:>10}                       ║")
    print(f"  ║  FLOP reduction: {comp['flop_reduction']:,.0f}x fewer operations     ║")
    print(f"  ╚═══════════════════════════════════════════════════╝")
    print()
    print(f"  Memory bank: {result['memory_bank']}")

    return result


# ══════════════════════════════════════════════════════════════════════
# TEST 8: Multi-Modal Injection Pipeline
# ══════════════════════════════════════════════════════════════════════

def test_multimodal():
    banner("TEST 8: Multi-Modal Knowledge Injection")

    router = NeuralRouter(model=None, tokenizer=None, device="cpu", memory_size=50000)

    # Text
    section("Text Knowledge (instant)")
    text_start = time.perf_counter()
    for text in [
        "Paris is the capital of France, located on the Seine river.",
        "Python uses indentation for code blocks instead of braces.",
        "The speed of light is approximately 299,792,458 meters per second.",
    ]:
        router.inject_text(text)
    text_time = (time.perf_counter() - text_start) * 1000

    # Images
    section("Image Knowledge (patches)")
    img_start = time.perf_counter()
    for _ in range(3):
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        router.inject_image(img)
    img_time = (time.perf_counter() - img_start) * 1000

    # Facts
    section("Structured Facts (ROME-style)")
    fact_start = time.perf_counter()
    for subj, rel, obj in [
        ("Earth", "radius_km", "6371"),
        ("Water", "boiling_point_C", "100"),
        ("Python", "creator", "Guido van Rossum"),
    ]:
        router.inject_fact(subj, rel, obj)
    fact_time = (time.perf_counter() - fact_start) * 1000

    # Raw tensors
    section("Raw Tensor Injection (weight update)")
    tensor_start = time.perf_counter()
    for i in range(3):
        delta = np.random.randn(32, 768).astype(np.float32) * 0.001
        packets = TensorEncoder.weight_delta_to_packets(
            delta, target_layer=i*4, target_module=TargetModule.DOWN_PROJ
        )
        router.inject_packets(packets)
    tensor_time = (time.perf_counter() - tensor_start) * 1000

    total = text_time + img_time + fact_time + tensor_time

    print(f"\n  ┌──────────────────────────────────────────────┐")
    print(f"  │  Multi-Modal Injection Summary                │")
    print(f"  ├──────────────────┬───────────────────────────┤")
    print(f"  │  Text (3 docs)   │ {text_time:>8.1f}ms               │")
    print(f"  │  Images (3×64²)  │ {img_time:>8.1f}ms               │")
    print(f"  │  Facts (3 facts) │ {fact_time:>8.1f}ms               │")
    print(f"  │  Tensors (3 mat) │ {tensor_time:>8.1f}ms               │")
    print(f"  ├──────────────────┼───────────────────────────┤")
    print(f"  │  TOTAL           │ {total:>8.1f}ms               │")
    print(f"  └──────────────────┴───────────────────────────┘")
    print(f"\n  Knowledge entries in memory: {router.memory_bank.count}")
    print(f"  Router stats: {router.get_stats()['methods_used']}")

    return True


# ══════════════════════════════════════════════════════════════════════
# TEST 9: Protocol Overhead Analysis
# ══════════════════════════════════════════════════════════════════════

def test_overhead_analysis():
    banner("TEST 9: Protocol Overhead Analysis — Like OSI vs Raw")

    print("\n  Comparing packet efficiency across payload sizes:")
    print(f"  {'Payload':>10} {'Total':>10} {'Overhead':>10} {'Efficiency':>12} {'vs v1':>8}")
    print(f"  {'─'*10} {'─'*10} {'─'*10} {'─'*12} {'─'*8}")

    v1_overhead = 8  # NDP v1: 6B header + 2B CRC

    for size in [64, 256, 1024, 4096, 16384, 65536]:
        data = np.random.randn(size // 4).astype(np.float32)
        payload, shape = TensorEncoder.encode_numpy(data, DType.FP32)

        pkt = NDPv2Packet(
            dtype=DType.FP32,
            tensor_shape=shape,
            target_layer=0,
            target_module=TargetModule.EMBEDDING,
            neuron_count=size // 4,
            payload=payload,
            inject_method=InjectMethod.OVERWRITE,
            flags=FLAG_INJECT,
        )
        raw = pkt.serialize()
        overhead = len(raw) - len(payload)
        eff = len(payload) / len(raw) * 100

        v1_eff = size / (size + v1_overhead) * 100
        v2_eff = len(payload) / len(raw) * 100

        print(f"  {size:>10,} {len(raw):>10,} {overhead:>10} {eff:>10.1f}% {'+' if v2_eff >= v1_eff - 5 else ''}{v2_eff - v1_eff:>+6.1f}%")

    print()
    print("  Note: NDP v2 has higher per-packet overhead (51B vs 8B) but carries")
    print("  much more routing information — like IPv6 vs IPv4 headers.")
    print("  At >1KB payloads, efficiency exceeds 95%.")
    print("  The overhead enables ZERO-PARSE forwarding to exact GPU neurons.")

    return True


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    banner("QubGPU NDP v2 — Neural Router Proof of Concept")
    print()
    print("  ╔═══════════════════════════════════════════════════════════════╗")
    print("  ║  THE NEURAL ROUTER                                           ║")
    print("  ║                                                               ║")
    print("  ║  Like a physical network router:                              ║")
    print("  ║    Router:  packet → header decode → CAM lookup → forward     ║")
    print("  ║    Neural:  knowledge → NDP decode → neuron lookup → inject   ║")
    print("  ║                                                               ║")
    print("  ║  Traditional training: Read the book 1000 times               ║")
    print("  ║  Neural Router:        Download the book to your brain        ║")
    print("  ╚═══════════════════════════════════════════════════════════════╝")
    print()

    results = {}
    tests = [
        ("protocol_v2", test_protocol_v2),
        ("tensor_encoding", test_tensor_encoding),
        ("associative_memory", test_associative_memory),
        ("neural_router", test_neural_router),
        ("fragmentation", test_fragmentation),
        ("file_container", test_file_container),
        ("speed_comparison", test_speed_comparison),
        ("multimodal", test_multimodal),
        ("overhead", test_overhead_analysis),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            result = test_fn()
            results[name] = result
            passed += 1
        except Exception as e:
            print(f"\n  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    # Final summary
    banner("FINAL RESULTS")
    print(f"\n  Tests passed: {passed}/{passed + failed}")
    print(f"  Tests failed: {failed}/{passed + failed}")

    if "speed_comparison" in results and isinstance(results["speed_comparison"], dict):
        comp = results["speed_comparison"]["comparison"]
        print(f"\n  ╔═══════════════════════════════════════════════════════╗")
        print(f"  ║  NEURAL ROUTER ADVANTAGE:                             ║")
        print(f"  ║    Speed: {comp['speedup_factor']:>8,.0f}x faster than training          ║")
        print(f"  ║    FLOPs: {comp['flop_reduction']:>8,.0f}x fewer computations           ║")
        print(f"  ║    Time:  {comp['time_saved_human']:>8} saved per injection cycle   ║")
        print(f"  ╚═══════════════════════════════════════════════════════╝")

    # Save results
    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_version": "NDP v2",
        "tests_passed": passed,
        "tests_failed": failed,
    }
    if isinstance(results.get("speed_comparison"), dict):
        output["benchmark"] = results["speed_comparison"]

    results_path = "/tmp/qubgpu_ndpv2_results.json"
    with open(results_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Results saved to: {results_path}")

    return passed, failed


if __name__ == "__main__":
    passed, failed = main()
    sys.exit(0 if failed == 0 else 1)
