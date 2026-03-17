#!/usr/bin/env python3
"""
QubGPU NDP Protocol — Comprehensive Multi-Modal Benchmark v2
Tests TEXT, IMAGE, and AUDIO data through:
  1. Standard JSONL pipeline (baseline)
  2. QubGPU NDP Knowledge Packets (optimized binary)

Measures: serialization speed, deserialization speed, file I/O,
          throughput, storage efficiency, and data integrity.
"""

import sys, os, json, time, struct, random, hashlib, io, math, statistics, base64
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protocol.qubgpu import (
    KnowledgePacket, QubGPUFile, Source, Destination, PayloadType,
    crc16, OVERHEAD, HEADER_SIZE, CRC_SIZE
)

import numpy as np

# ── Color output ──
G = "\033[92m"; B = "\033[94m"; Y = "\033[93m"; R = "\033[91m"
M = "\033[95m"; C = "\033[96m"; W = "\033[97m"; D = "\033[0m"
BOLD = "\033[1m"

def banner(text):
    print(f"\n{BOLD}{C}{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}{D}\n")

def section(text):
    print(f"\n{BOLD}{B}-- {text} --{D}")

def metric(name, value, unit="", color=G):
    print(f"  {W}{name:.<45s}{D} {color}{value}{D} {unit}")

def speedup_line(name, ratio):
    color = G if ratio >= 1.0 else R
    if ratio < 1.0:
        print(f"  {W}{name:.<45s}{D} {color}{1/ratio:.1f}x slower{D}")
    else:
        print(f"  {W}{name:.<45s}{D} {color}{ratio:.1f}x faster{D}")

def fmt(n):
    if n >= 1000000: return f"{n/1000000:.1f}M"
    if n >= 1000: return f"{n/1000:.1f}K"
    return str(int(n))


# ======================================================================
# DATA GENERATORS
# ======================================================================

def generate_text_samples(n=5000, avg_tokens=128):
    vocab = [
        "the", "a", "is", "was", "are", "were", "be", "been", "have", "has",
        "do", "did", "will", "would", "could", "should", "can", "may", "might",
        "function", "class", "def", "return", "import", "from", "for", "while",
        "if", "else", "elif", "try", "except", "with", "as", "in", "not",
        "and", "or", "True", "False", "None", "self", "print", "int", "str",
        "list", "dict", "set", "tuple", "len", "range", "enumerate", "zip",
        "machine", "learning", "neural", "network", "training", "model",
        "gradient", "loss", "optimizer", "batch", "epoch", "layer", "weight",
        "attention", "transformer", "embedding", "token", "sequence", "encoder",
        "decoder", "activation", "relu", "sigmoid", "softmax", "dropout",
        "data", "input", "output", "tensor", "matrix", "vector", "dimension",
    ]
    samples = []
    for _ in range(n):
        inst_len = random.randint(avg_tokens // 2, avg_tokens * 2)
        out_len = random.randint(avg_tokens // 4, avg_tokens)
        instruction = " ".join(random.choices(vocab, k=inst_len))
        output = " ".join(random.choices(vocab, k=out_len))
        samples.append({"instruction": instruction, "output": output})
    return samples

def generate_image_data(n=2000, size=(64, 64, 3)):
    h, w, c = size
    images = []
    for _ in range(n):
        img = np.random.randn(h, w, c).astype(np.float16)
        images.append(img.tobytes())
    return images, size

def generate_audio_data(n=2000, sample_rate=16000, duration_ms=500):
    samples_per_clip = int(sample_rate * duration_ms / 1000)
    clips = []
    for _ in range(n):
        t = np.linspace(0, duration_ms / 1000, samples_per_clip)
        freq = random.uniform(200, 4000)
        wave = np.sin(2 * np.pi * freq * t) * 0.5
        wave += np.random.randn(samples_per_clip) * 0.1
        audio = (wave * 32767).astype(np.int16)
        clips.append(audio.tobytes())
    return clips, sample_rate


# ======================================================================
# BENCHMARKS
# ======================================================================

def bench_text(samples, tmpdir):
    jpath = os.path.join(tmpdir, "text.jsonl")
    t0 = time.perf_counter()
    with open(jpath, 'w') as f:
        for s in samples:
            f.write(json.dumps(s) + '\n')
    j_write = time.perf_counter() - t0
    j_size = os.path.getsize(jpath)

    t0 = time.perf_counter()
    with open(jpath, 'r') as f:
        for line in f:
            json.loads(line)
    j_read = time.perf_counter() - t0

    npath = os.path.join(tmpdir, "text.qubgpu")
    t0 = time.perf_counter()
    packets = []
    for s in samples:
        payload = (s['instruction'] + '\x00' + s['output']).encode('utf-8')
        if len(payload) > 65535:
            payload = payload[:65535]
        packets.append(KnowledgePacket(
            source=Source.TEXT_CORPUS,
            destination=Destination.EMBEDDING,
            type_id=PayloadType.RAW_UTF8,
            payload=payload,
        ))
    n_encode = time.perf_counter() - t0

    t0 = time.perf_counter()
    n_size = QubGPUFile.write(npath, packets, dataset_name="text")
    n_write = time.perf_counter() - t0

    t0 = time.perf_counter()
    QubGPUFile.read(npath)
    n_read = time.perf_counter() - t0

    raw = sum(len(s['instruction'].encode()) + len(s['output'].encode()) for s in samples)
    return {
        'type': 'TEXT', 'count': len(samples), 'raw_bytes': raw,
        'jsonl': {'write': j_write, 'read': j_read, 'size': j_size},
        'ndp': {'encode': n_encode, 'write': n_write, 'read': n_read, 'size': n_size},
    }

def bench_binary(data_list, tmpdir, src_type, name, desc):
    raw_total = sum(len(d) for d in data_list)

    jpath = os.path.join(tmpdir, f"{name}.jsonl")
    t0 = time.perf_counter()
    with open(jpath, 'w') as f:
        for i, d in enumerate(data_list):
            f.write(json.dumps({"id": i, "data": base64.b64encode(d).decode('ascii')}) + '\n')
    j_write = time.perf_counter() - t0
    j_size = os.path.getsize(jpath)

    t0 = time.perf_counter()
    with open(jpath, 'r') as f:
        for line in f:
            rec = json.loads(line)
            base64.b64decode(rec['data'])
    j_read = time.perf_counter() - t0

    payload_type = PayloadType.FLOAT16 if src_type == Source.IMAGE_DATA else PayloadType.INT8_QUANT
    npath = os.path.join(tmpdir, f"{name}.qubgpu")

    t0 = time.perf_counter()
    packets = []
    for d in data_list:
        offset = 0
        while offset < len(d):
            chunk = d[offset:offset + 65535]
            packets.append(KnowledgePacket(
                source=src_type,
                destination=Destination.EMBEDDING,
                type_id=payload_type,
                payload=chunk,
            ))
            offset += 65535
    n_encode = time.perf_counter() - t0

    t0 = time.perf_counter()
    n_size = QubGPUFile.write(npath, packets, dataset_name=name)
    n_write = time.perf_counter() - t0

    t0 = time.perf_counter()
    QubGPUFile.read(npath)
    n_read = time.perf_counter() - t0

    return {
        'type': desc, 'count': len(data_list), 'packets': len(packets),
        'raw_bytes': raw_total,
        'jsonl': {'write': j_write, 'read': j_read, 'size': j_size},
        'ndp': {'encode': n_encode, 'write': n_write, 'read': n_read, 'size': n_size},
    }


def bench_throughput(iterations=10000):
    payload_sizes = [64, 256, 1024, 4096, 16384]
    results = {}
    for psize in payload_sizes:
        payload = os.urandom(psize)
        pkt = KnowledgePacket(
            source=Source.TEXT_CORPUS, destination=Destination.EMBEDDING,
            type_id=PayloadType.RAW_UTF8, payload=payload,
        )
        t0 = time.perf_counter()
        for _ in range(iterations):
            raw = pkt.serialize()
        ndp_ser = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(iterations):
            KnowledgePacket.deserialize(raw)
        ndp_deser = time.perf_counter() - t0

        json_obj = {"s": 1, "d": 255, "t": 2, "p": payload.hex()}
        t0 = time.perf_counter()
        for _ in range(iterations):
            json_str = json.dumps(json_obj)
        json_ser = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(iterations):
            json.loads(json_str)
        json_deser = time.perf_counter() - t0

        ndp_bytes = psize + OVERHEAD
        json_bytes = len(json_str)
        results[psize] = {
            'ndp_ser_rate': iterations / ndp_ser,
            'ndp_deser_rate': iterations / ndp_deser,
            'json_ser_rate': iterations / json_ser,
            'json_deser_rate': iterations / json_deser,
            'ser_speedup': (iterations / ndp_ser) / (iterations / json_ser),
            'deser_speedup': (iterations / ndp_deser) / (iterations / json_deser),
            'ndp_bytes': ndp_bytes,
            'json_bytes': json_bytes,
            'size_ratio': json_bytes / ndp_bytes,
        }
    return results


def bench_mmap(tmpdir, n=20000):
    npath = os.path.join(tmpdir, "mmap.qubgpu")
    jpath = os.path.join(tmpdir, "mmap.jsonl")

    packets = [KnowledgePacket(
        source=Source.TEXT_CORPUS, destination=Destination.EMBEDDING,
        type_id=PayloadType.RAW_UTF8,
        payload=os.urandom(random.randint(64, 512)),
    ) for _ in range(n)]

    QubGPUFile.write(npath, packets, dataset_name="mmap")
    nsize = os.path.getsize(npath)

    with open(jpath, 'w') as f:
        for p in packets:
            f.write(json.dumps({"p": p.payload.hex()}) + '\n')
    jsize = os.path.getsize(jpath)

    t0 = time.perf_counter()
    QubGPUFile.read(npath)
    full_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in QubGPUFile.read_mmap(npath):
        pass
    mmap_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    with open(jpath, 'r') as f:
        for line in f:
            json.loads(line)
    jsonl_time = time.perf_counter() - t0

    return {
        'n': n,
        'ndp_size_mb': nsize / 1024 / 1024,
        'jsonl_size_mb': jsize / 1024 / 1024,
        'full_time': full_time,
        'mmap_time': mmap_time,
        'jsonl_time': jsonl_time,
    }


def bench_crc(n=10000):
    detected = 0
    for _ in range(n):
        payload = os.urandom(random.randint(32, 512))
        pkt = KnowledgePacket(
            source=Source.TEXT_CORPUS, destination=Destination.EMBEDDING,
            type_id=PayloadType.RAW_UTF8, payload=payload,
        )
        raw = bytearray(pkt.serialize())
        # Only flip bits in non-preamble bytes (HEADER[1:] + payload + CRC)
        flippable = list(range(1, len(raw)))
        for _ in range(random.randint(1, 3)):
            idx = random.choice(flippable)
            raw[idx] ^= (1 << random.randint(0, 7))
        try:
            result = KnowledgePacket.deserialize(bytes(raw))
            if result is None:
                detected += 1
        except ValueError:
            detected += 1
    return detected, n


# ======================================================================
# MAIN
# ======================================================================

def main():
    banner("QubGPU NDP Protocol -- Multi-Modal Benchmark Suite v2")
    print(f"  {W}CRC Engine:{D} ", end="")
    try:
        import crcmod
        print(f"{G}C-accelerated (crcmod){D}")
    except ImportError:
        print(f"{Y}Pure Python (fallback){D}")
    print()

    tmpdir = "/tmp/qubgpu_bench"
    os.makedirs(tmpdir, exist_ok=True)

    all_results = []

    # --- TEXT ---
    section("1. TEXT -- 5,000 instruction-output pairs")
    text_samples = generate_text_samples(5000, 128)
    r = bench_text(text_samples, tmpdir)
    all_results.append(r)
    raw_mb = r['raw_bytes'] / 1024 / 1024
    j = r['jsonl']; n = r['ndp']
    metric("Raw text data", f"{raw_mb:.1f}", "MB")
    metric("JSONL: write", f"{j['write']:.3f}s -> {r['count']/j['write']:.0f} samples/sec")
    metric("JSONL: read+parse", f"{j['read']:.3f}s -> {r['count']/j['read']:.0f} samples/sec")
    metric("JSONL: file size", f"{j['size']/1024/1024:.2f}", "MB")
    metric("NDP:   encode", f"{n['encode']:.3f}s -> {r['count']/n['encode']:.0f} samples/sec")
    metric("NDP:   write .qubgpu", f"{n['write']:.3f}s -> {r['count']/n['write']:.0f} samples/sec")
    metric("NDP:   read+deser", f"{n['read']:.3f}s -> {r['count']/n['read']:.0f} samples/sec")
    metric("NDP:   file size", f"{n['size']/1024/1024:.2f}", "MB")
    write_ratio = j['write'] / (n['encode'] + n['write'])
    read_ratio = j['read'] / n['read']
    size_save = (1 - n['size'] / j['size']) * 100
    eff = r['raw_bytes'] / n['size'] * 100
    speedup_line("Write speedup (NDP vs JSONL)", write_ratio)
    speedup_line("Read speedup (NDP vs JSONL)", read_ratio)
    metric("Storage efficiency", f"{eff:.1f}", "%")
    metric("File size reduction", f"{size_save:.1f}", "%", G if size_save > 0 else R)

    # --- IMAGE ---
    section("2. IMAGE -- 2,000 x 64x64 RGB float16 tensors")
    images, isz = generate_image_data(2000, (64, 64, 3))
    r = bench_binary(images, tmpdir, Source.IMAGE_DATA, "image", "IMAGE")
    all_results.append(r)
    j = r['jsonl']; n = r['ndp']
    metric("Raw image data", f"{r['raw_bytes']/1024/1024:.1f}", "MB")
    metric("JSONL+B64: write", f"{j['write']:.3f}s -> {r['count']/j['write']:.0f} img/sec")
    metric("JSONL+B64: read+decode", f"{j['read']:.3f}s -> {r['count']/j['read']:.0f} img/sec")
    metric("JSONL+B64: file size", f"{j['size']/1024/1024:.1f}", "MB")
    metric("JSONL+B64: bloat ratio", f"{j['size']/r['raw_bytes']:.2f}x", color=R)
    metric("NDP: encode", f"{n['encode']:.3f}s -> {r['packets']/max(n['encode'],0.001):.0f} pkt/sec")
    metric("NDP: write .qubgpu", f"{n['write']:.3f}s -> {r['packets']/n['write']:.0f} pkt/sec")
    metric("NDP: read+deser", f"{n['read']:.3f}s -> {r['packets']/n['read']:.0f} pkt/sec")
    metric("NDP: file size", f"{n['size']/1024/1024:.1f}", "MB")
    write_ratio = j['write'] / (n['encode'] + n['write'])
    read_ratio = j['read'] / n['read']
    size_save = (1 - n['size'] / j['size']) * 100
    speedup_line("Write speedup (NDP vs JSONL+B64)", write_ratio)
    speedup_line("Read speedup (NDP vs JSONL+B64)", read_ratio)
    metric("File size reduction", f"{size_save:.1f}", "%", G if size_save > 0 else R)

    # --- AUDIO ---
    section("3. AUDIO -- 2,000 x 500ms @ 16kHz PCM16")
    audio, sr = generate_audio_data(2000, 16000, 500)
    r = bench_binary(audio, tmpdir, Source.AUDIO_DATA, "audio", "AUDIO")
    all_results.append(r)
    j = r['jsonl']; n = r['ndp']
    metric("Raw audio data", f"{r['raw_bytes']/1024/1024:.1f}", "MB")
    metric("JSONL+B64: write", f"{j['write']:.3f}s -> {r['count']/j['write']:.0f} clip/sec")
    metric("JSONL+B64: read+decode", f"{j['read']:.3f}s -> {r['count']/j['read']:.0f} clip/sec")
    metric("JSONL+B64: file size", f"{j['size']/1024/1024:.1f}", "MB")
    metric("JSONL+B64: bloat ratio", f"{j['size']/r['raw_bytes']:.2f}x", color=R)
    metric("NDP: encode", f"{n['encode']:.3f}s -> {r['packets']/max(n['encode'],0.001):.0f} pkt/sec")
    metric("NDP: write .qubgpu", f"{n['write']:.3f}s -> {r['packets']/n['write']:.0f} pkt/sec")
    metric("NDP: read+deser", f"{n['read']:.3f}s -> {r['packets']/n['read']:.0f} pkt/sec")
    metric("NDP: file size", f"{n['size']/1024/1024:.1f}", "MB")
    write_ratio = j['write'] / (n['encode'] + n['write'])
    read_ratio = j['read'] / n['read']
    size_save = (1 - n['size'] / j['size']) * 100
    speedup_line("Write speedup (NDP vs JSONL+B64)", write_ratio)
    speedup_line("Read speedup (NDP vs JSONL+B64)", read_ratio)
    metric("File size reduction", f"{size_save:.1f}", "%", G if size_save > 0 else R)

    # --- THROUGHPUT ---
    section("4. Raw Packet Ser/Deser Throughput (10K iterations)")
    tp = bench_throughput(10000)
    print(f"\n  {'Size':>7s}  {'NDP ser/s':>11s}  {'JSON ser/s':>11s}  {'Ser x':>7s}"
          f"  {'NDP des/s':>11s}  {'JSON des/s':>11s}  {'Des x':>7s}"
          f"  {'NDP B':>6s}  {'JSON B':>7s}  {'Sz x':>5s}")
    print(f"  {'---':>7s}  {'---':>11s}  {'---':>11s}  {'---':>7s}  {'---':>11s}  {'---':>11s}  {'---':>7s}  {'---':>6s}  {'---':>7s}  {'---':>5s}")
    for psize in sorted(tp.keys()):
        t = tp[psize]
        print(f"  {psize:>6d}B  {fmt(t['ndp_ser_rate']):>11s}  {fmt(t['json_ser_rate']):>11s}  "
              f"{G}{t['ser_speedup']:>6.1f}x{D}  "
              f"{fmt(t['ndp_deser_rate']):>11s}  {fmt(t['json_deser_rate']):>11s}  "
              f"{G}{t['deser_speedup']:>6.1f}x{D}  "
              f"{t['ndp_bytes']:>5d}B  {t['json_bytes']:>6d}B  "
              f"{G}{t['size_ratio']:>4.1f}x{D}")

    # --- MMAP ---
    section("5. Memory-Mapped Streaming (20K packets)")
    mm = bench_mmap(tmpdir, 20000)
    metric("NDP file size", f"{mm['ndp_size_mb']:.1f}", "MB")
    metric("JSONL file size", f"{mm['jsonl_size_mb']:.1f}", "MB")
    metric("NDP full-load time", f"{mm['full_time']:.3f}", "sec")
    metric("NDP mmap stream time", f"{mm['mmap_time']:.3f}", "sec")
    metric("JSONL parse time", f"{mm['jsonl_time']:.3f}", "sec")
    speedup_line("NDP full-load vs JSONL", mm['jsonl_time'] / mm['full_time'])
    speedup_line("NDP mmap vs JSONL", mm['jsonl_time'] / mm['mmap_time'])

    # --- CRC ---
    section("6. CRC-16 Integrity (10K corrupted packets)")
    detected, total = bench_crc(10000)
    metric("Tested", str(total))
    metric("Detected", str(detected), color=G)
    metric("Detection rate", f"{detected/total*100:.2f}", "%", G)

    # ===================================================================
    banner("FINAL RESULTS")

    write_ups = []
    read_ups = []
    size_saves = []
    for r in all_results:
        j = r['jsonl']; n = r['ndp']
        w = j['write'] / (n['encode'] + n['write'])
        rd = j['read'] / n['read']
        ss = (1 - n['size'] / j['size']) * 100
        write_ups.append(w)
        read_ups.append(rd)
        size_saves.append(ss)

    avg_tp_ser = statistics.mean([t['ser_speedup'] for t in tp.values()])
    avg_tp_deser = statistics.mean([t['deser_speedup'] for t in tp.values()])
    avg_size_ratio = statistics.mean([t['size_ratio'] for t in tp.values()])

    print(f"  {BOLD}{'Data Type':<12s}  {'Write x':>10s}  {'Read x':>10s}  {'Size Saved':>10s}{D}")
    print(f"  {'---':<12s}  {'---':>10s}  {'---':>10s}  {'---':>10s}")
    labels = ['Text', 'Image', 'Audio']
    for i in range(3):
        w = write_ups[i]; rd = read_ups[i]; ss = size_saves[i]
        wc = G if w >= 1 else Y
        rc = G if rd >= 1 else Y
        print(f"  {labels[i]:<12s}  {wc}{w:>9.1f}x{D}  {rc}{rd:>9.1f}x{D}  {G}{ss:>9.1f}%{D}")

    print(f"\n  {BOLD}Raw Packet Throughput (avg):{D}")
    print(f"  Serialize:   NDP is {G}{avg_tp_ser:.1f}x{D} faster than JSON")
    print(f"  Deserialize: NDP is {G}{avg_tp_deser:.1f}x{D} faster than JSON")
    print(f"  Size:        JSON is {G}{avg_size_ratio:.1f}x{D} larger than NDP")

    print(f"\n  {BOLD}Storage Impact:{D}")
    for i, label in enumerate(labels):
        j_mb = all_results[i]['jsonl']['size'] / 1024 / 1024
        n_mb = all_results[i]['ndp']['size'] / 1024 / 1024
        print(f"  {label}: {R}{j_mb:.1f}MB{D} (JSONL) -> {G}{n_mb:.1f}MB{D} (NDP) = {G}{size_saves[i]:.0f}%{D} savings")

    print(f"\n  {BOLD}Reliability:{D}")
    print(f"  CRC-16 error detection: {G}{detected}/{total} = {detected/total*100:.2f}%{D}")

    overall_ser = avg_tp_ser
    overall_size = avg_size_ratio
    mmap_adv = mm['jsonl_time'] / mm['mmap_time']
    combined = overall_ser * overall_size

    print(f"\n  {BOLD}{C}+-------------------------------------------------------+{D}")
    print(f"  {BOLD}{C}|  QubGPU NDP vs JSON/JSONL -- Overall Advantage         |{D}")
    print(f"  {BOLD}{C}|                                                       |{D}")
    print(f"  {BOLD}{C}|  Serialization throughput:  {G}{overall_ser:>6.1f}x faster{C}             |{D}")
    print(f"  {BOLD}{C}|  Storage efficiency:       {G}{overall_size:>6.1f}x smaller{C}            |{D}")
    print(f"  {BOLD}{C}|  Mmap streaming:           {G}{mmap_adv:>6.1f}x faster{C}             |{D}")
    print(f"  {BOLD}{C}|  Data integrity:           {G}   {detected/total*100:.1f}% detection{C}        |{D}")
    print(f"  {BOLD}{C}|                                                       |{D}")
    print(f"  {BOLD}{C}|  Combined throughput x size: {G}{combined:>6.1f}x effective gain{C}    |{D}")
    print(f"  {BOLD}{C}+-------------------------------------------------------+{D}")

    # Save machine-readable results
    summary = {
        "text": {"jsonl_mb": all_results[0]['jsonl']['size']/1024/1024, "ndp_mb": all_results[0]['ndp']['size']/1024/1024, "write_speedup": write_ups[0], "read_speedup": read_ups[0], "size_savings_pct": size_saves[0]},
        "image": {"jsonl_mb": all_results[1]['jsonl']['size']/1024/1024, "ndp_mb": all_results[1]['ndp']['size']/1024/1024, "write_speedup": write_ups[1], "read_speedup": read_ups[1], "size_savings_pct": size_saves[1]},
        "audio": {"jsonl_mb": all_results[2]['jsonl']['size']/1024/1024, "ndp_mb": all_results[2]['ndp']['size']/1024/1024, "write_speedup": write_ups[2], "read_speedup": read_ups[2], "size_savings_pct": size_saves[2]},
        "throughput": {"avg_ser_speedup": avg_tp_ser, "avg_deser_speedup": avg_tp_deser, "avg_size_ratio": avg_size_ratio},
        "mmap_speedup": mmap_adv,
        "crc_detection_pct": detected/total*100,
        "combined_gain": combined,
    }
    with open(os.path.join(tmpdir, "results.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n  {BOLD}{G}Benchmark complete.{D}\n")


if __name__ == "__main__":
    main()
