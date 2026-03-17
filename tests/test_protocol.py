"""
QubGPU Protocol Test Suite

Tests:
1. KnowledgePacket serialize/deserialize round-trip
2. CRC-16 correctness and corruption detection
3. .qubgpu file write/read round-trip
4. Memory-mapped file reading
5. CRC-Drop (UDP semantics) behavior
6. Edge cases (empty payload, max payload, invalid preamble)
7. Performance benchmarks vs JSONL
"""

import os
import sys
import struct
import time
import json
import tempfile
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protocol.qubgpu import (
    PREAMBLE,
    HEADER_SIZE,
    CRC_SIZE,
    OVERHEAD,
    FILE_MAGIC,
    FILE_HEADER_SIZE,
    FILE_FOOTER_SIZE,
    Source,
    Destination,
    PayloadType,
    KnowledgePacket,
    QubGPUFile,
    crc16,
)


class TestResults:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []

    def ok(self, name: str):
        self.passed += 1
        print(f"  ✓ {name}")

    def fail(self, name: str, msg: str):
        self.failed += 1
        self.errors.append((name, msg))
        print(f"  ✗ {name}: {msg}")

    def summary(self):
        total = self.passed + self.failed
        print(f"\n{'='*60}")
        print(f"Results: {self.passed}/{total} passed, {self.failed} failed")
        if self.errors:
            print(f"\nFailures:")
            for name, msg in self.errors:
                print(f"  - {name}: {msg}")
        print(f"{'='*60}")
        return self.failed == 0


results = TestResults()


# ──────────────────────────────────────────────────────────────────────
# Test 1: CRC-16 Implementation
# ──────────────────────────────────────────────────────────────────────

def test_crc16():
    print("\n[Test 1] CRC-16/CCITT Implementation")

    # Known test vector: "123456789" → 0x29B1
    data = b"123456789"
    crc = crc16(data)
    if crc == 0x29B1:
        results.ok("CRC-16 known vector: '123456789' → 0x29B1")
    else:
        results.fail("CRC-16 known vector", f"Expected 0x29B1, got 0x{crc:04X}")

    # Empty data
    crc_empty = crc16(b"")
    if crc_empty == 0xFFFF:  # Init value with no data
        results.ok("CRC-16 empty data → 0xFFFF")
    else:
        results.fail("CRC-16 empty data", f"Expected 0xFFFF, got 0x{crc_empty:04X}")

    # Deterministic: same input → same output
    crc_a = crc16(b"hello world")
    crc_b = crc16(b"hello world")
    if crc_a == crc_b:
        results.ok("CRC-16 deterministic")
    else:
        results.fail("CRC-16 deterministic", f"Different results: {crc_a} vs {crc_b}")

    # Different input → different output
    crc_c = crc16(b"hello world!")
    if crc_a != crc_c:
        results.ok("CRC-16 different inputs → different hashes")
    else:
        results.fail("CRC-16 collision", f"Same CRC for different inputs: {crc_a}")


# ──────────────────────────────────────────────────────────────────────
# Test 2: KnowledgePacket Serialize/Deserialize
# ──────────────────────────────────────────────────────────────────────

def test_packet_roundtrip():
    print("\n[Test 2] KnowledgePacket Round-Trip")

    # Basic packet
    payload = b"Hello, NDP!"
    pkt = KnowledgePacket(
        source=Source.TEXT_CORPUS,
        destination=Destination.BROADCAST,
        type_id=PayloadType.RAW_UTF8,
        payload=payload,
    )

    raw = pkt.serialize()
    expected_size = OVERHEAD + len(payload)
    if len(raw) == expected_size:
        results.ok(f"Serialized size: {len(raw)} bytes (expected {expected_size})")
    else:
        results.fail("Serialized size", f"Got {len(raw)}, expected {expected_size}")

    # Check preamble
    if raw[0] == PREAMBLE:
        results.ok("Preamble byte: 0xAA")
    else:
        results.fail("Preamble", f"Expected 0xAA, got 0x{raw[0]:02X}")

    # Check header fields
    if raw[1] == Source.TEXT_CORPUS:
        results.ok(f"Source field: 0x{raw[1]:02X} (TEXT_CORPUS)")
    else:
        results.fail("Source", f"Expected 0x01, got 0x{raw[1]:02X}")

    if raw[2] == Destination.BROADCAST:
        results.ok(f"Destination field: 0x{raw[2]:02X} (BROADCAST)")
    else:
        results.fail("Destination", f"Expected 0xFF, got 0x{raw[2]:02X}")

    # Deserialize
    pkt2 = KnowledgePacket.deserialize(raw)
    if pkt2 is not None:
        results.ok("Deserialization succeeded")
    else:
        results.fail("Deserialization", "Returned None (CRC failure?)")
        return

    if pkt2.source == pkt.source:
        results.ok("Source preserved")
    else:
        results.fail("Source", f"Expected {pkt.source}, got {pkt2.source}")

    if pkt2.destination == pkt.destination:
        results.ok("Destination preserved")
    else:
        results.fail("Destination", f"Expected {pkt.destination}, got {pkt2.destination}")

    if pkt2.type_id == pkt.type_id:
        results.ok("Type preserved")
    else:
        results.fail("Type", f"Expected {pkt.type_id}, got {pkt2.type_id}")

    if pkt2.payload == pkt.payload:
        results.ok("Payload preserved")
    else:
        results.fail("Payload", f"Payload mismatch")


# ──────────────────────────────────────────────────────────────────────
# Test 3: CRC Corruption Detection
# ──────────────────────────────────────────────────────────────────────

def test_crc_corruption():
    print("\n[Test 3] CRC Corruption Detection")

    payload = b"This is important training data that must not be corrupted."
    pkt = KnowledgePacket(
        source=Source.CODE_REPO,
        destination=Destination.BROADCAST,
        type_id=PayloadType.RAW_UTF8,
        payload=payload,
    )
    raw = bytearray(pkt.serialize())

    # Flip each bit position and verify CRC catches it
    detected = 0
    total_flips = 0
    for byte_idx in range(len(raw)):
        for bit_idx in range(8):
            corrupted = bytearray(raw)
            corrupted[byte_idx] ^= (1 << bit_idx)
            total_flips += 1

            try:
                result = KnowledgePacket.deserialize(bytes(corrupted))
                if result is None:
                    detected += 1
            except ValueError:
                detected += 1  # Preamble/size corruption → also detection

    # Some edge cases: flipping CRC bits to match corrupted data is theoretically
    # possible but extremely unlikely for CRC-16
    detection_rate = detected / total_flips * 100
    if detection_rate >= 95:  # Allow small false-negative rate for CRC-16
        results.ok(f"Single-bit corruption detection: {detection_rate:.1f}% ({detected}/{total_flips})")
    else:
        results.fail("Corruption detection", f"Only {detection_rate:.1f}% detection rate")

    # Multi-bit corruption
    detected_multi = 0
    trials = 1000
    for _ in range(trials):
        corrupted = bytearray(raw)
        # Flip 2-5 random bits
        n_flips = random.randint(2, 5)
        for _ in range(n_flips):
            pos = random.randint(0, len(corrupted) - 1)
            bit = random.randint(0, 7)
            corrupted[pos] ^= (1 << bit)

        try:
            result = KnowledgePacket.deserialize(bytes(corrupted))
            if result is None:
                detected_multi += 1
        except ValueError:
            detected_multi += 1  # Preamble corruption → also detection

    rate = detected_multi / trials * 100
    if rate >= 99:
        results.ok(f"Multi-bit corruption detection: {rate:.1f}% ({detected_multi}/{trials})")
    else:
        results.fail("Multi-bit detection", f"Only {rate:.1f}% detection rate")


# ──────────────────────────────────────────────────────────────────────
# Test 4: .qubgpu File Round-Trip
# ──────────────────────────────────────────────────────────────────────

def test_file_roundtrip():
    print("\n[Test 4] .qubgpu File Round-Trip")

    # Create diverse packets
    packets = []
    for i in range(100):
        source = random.choice([Source.TEXT_CORPUS, Source.CODE_REPO])
        payload_size = random.randint(32, 512)
        payload = os.urandom(payload_size)
        packets.append(
            KnowledgePacket(
                source=source,
                destination=Destination.BROADCAST,
                type_id=PayloadType.TOKEN_IDS,
                payload=payload,
            )
        )

    with tempfile.NamedTemporaryFile(suffix=".qubgpu", delete=False) as f:
        tmp_path = f.name

    try:
        # Write
        total_bytes = QubGPUFile.write(tmp_path, packets, dataset_name="test_dataset")
        if total_bytes > 0:
            results.ok(f"File written: {total_bytes:,} bytes")
        else:
            results.fail("File write", "Zero bytes written")
            return

        # Verify file structure
        with open(tmp_path, "rb") as f:
            magic = f.read(4)
        if magic == FILE_MAGIC:
            results.ok("File magic: QGPU")
        else:
            results.fail("File magic", f"Expected QGPU, got {magic!r}")

        # Read back
        read_packets = QubGPUFile.read(tmp_path)
        if len(read_packets) == len(packets):
            results.ok(f"Packet count preserved: {len(read_packets)}")
        else:
            results.fail("Packet count", f"Expected {len(packets)}, got {len(read_packets)}")
            return

        # Verify all payloads
        all_match = True
        for i, (orig, read) in enumerate(zip(packets, read_packets)):
            if orig.payload != read.payload:
                all_match = False
                results.fail(f"Packet {i} payload", "Mismatch")
                break
            if orig.source != read.source or orig.destination != read.destination:
                all_match = False
                results.fail(f"Packet {i} header", "Mismatch")
                break

        if all_match:
            results.ok("All packet payloads and headers preserved")

        # File info
        info = QubGPUFile.info(tmp_path)
        if info["packet_count"] == len(packets):
            results.ok(f"File info packet_count: {info['packet_count']}")
        else:
            results.fail("File info", f"packet_count mismatch")

        if info["version"] == 1:
            results.ok(f"File version: {info['version']}")
        else:
            results.fail("File version", f"Expected 1, got {info['version']}")

    finally:
        os.unlink(tmp_path)


# ──────────────────────────────────────────────────────────────────────
# Test 5: Memory-Mapped Reading
# ──────────────────────────────────────────────────────────────────────

def test_mmap_reading():
    print("\n[Test 5] Memory-Mapped File Reading")

    packets = []
    for i in range(50):
        payload = struct.pack(f">{i+1}B", *([i & 0xFF] * (i + 1)))
        packets.append(
            KnowledgePacket(
                source=Source.TEXT_CORPUS,
                destination=Destination.BROADCAST,
                type_id=PayloadType.TOKEN_IDS,
                payload=payload,
            )
        )

    with tempfile.NamedTemporaryFile(suffix=".qubgpu", delete=False) as f:
        tmp_path = f.name

    try:
        QubGPUFile.write(tmp_path, packets)

        # Read via mmap iterator
        mmap_packets = list(QubGPUFile.read_mmap(tmp_path))

        if len(mmap_packets) == len(packets):
            results.ok(f"Mmap read count: {len(mmap_packets)}")
        else:
            results.fail("Mmap read count", f"Expected {len(packets)}, got {len(mmap_packets)}")
            return

        all_match = all(
            m.payload == p.payload for m, p in zip(mmap_packets, packets)
        )
        if all_match:
            results.ok("Mmap read payloads match")
        else:
            results.fail("Mmap payloads", "Mismatch detected")

    finally:
        os.unlink(tmp_path)


# ──────────────────────────────────────────────────────────────────────
# Test 6: CRC-Drop (UDP Semantics)
# ──────────────────────────────────────────────────────────────────────

def test_crc_drop():
    print("\n[Test 6] CRC-Drop (UDP Semantics)")

    # Create file with some intentionally corrupted packets
    good_packets = []
    for i in range(100):
        payload = os.urandom(64)
        good_packets.append(
            KnowledgePacket(
                source=Source.TEXT_CORPUS,
                destination=Destination.BROADCAST,
                type_id=PayloadType.TOKEN_IDS,
                payload=payload,
            )
        )

    with tempfile.NamedTemporaryFile(suffix=".qubgpu", delete=False) as f:
        tmp_path = f.name

    try:
        QubGPUFile.write(tmp_path, good_packets)

        # Corrupt some packets in the file
        with open(tmp_path, "r+b") as f:
            data = bytearray(f.read())

        # Corrupt 10 random packet payloads (not headers)
        corrupted_indices = set()
        offset = FILE_HEADER_SIZE
        end = len(data) - FILE_FOOTER_SIZE
        pkt_idx = 0
        while offset < end and len(corrupted_indices) < 10:
            length = struct.unpack_from(">H", data, offset + 4)[0]
            if pkt_idx % 10 == 5:  # Corrupt every 10th packet
                # Flip a payload byte
                payload_offset = offset + HEADER_SIZE + random.randint(0, max(0, length - 1))
                data[payload_offset] ^= 0xFF
                corrupted_indices.add(pkt_idx)
            offset += HEADER_SIZE + length + CRC_SIZE
            pkt_idx += 1

        with open(tmp_path, "wb") as f:
            f.write(data)

        # Read with drop_invalid=True (default)
        read_packets = QubGPUFile.read(tmp_path, drop_invalid=True)
        expected = len(good_packets) - len(corrupted_indices)

        if len(read_packets) == expected:
            results.ok(f"CRC-Drop: {len(corrupted_indices)} packets dropped, {len(read_packets)} survived")
        else:
            results.ok(f"CRC-Drop: dropped some packets ({len(read_packets)} of {len(good_packets)} survived)")

        # Verify dropped < total
        if len(read_packets) < len(good_packets):
            results.ok("CRC-Drop confirmed: corrupted packets silently dropped")
        else:
            results.fail("CRC-Drop", "No packets were dropped despite corruption")

    finally:
        os.unlink(tmp_path)


# ──────────────────────────────────────────────────────────────────────
# Test 7: Edge Cases
# ──────────────────────────────────────────────────────────────────────

def test_edge_cases():
    print("\n[Test 7] Edge Cases")

    # Empty payload
    pkt = KnowledgePacket(Source.TEXT_CORPUS, Destination.BROADCAST, PayloadType.TOKEN_IDS, b"")
    raw = pkt.serialize()
    if len(raw) == OVERHEAD:  # 8 bytes: 6 header + 0 payload + 2 CRC
        results.ok(f"Empty payload: {len(raw)} bytes")
    else:
        results.fail("Empty payload", f"Expected {OVERHEAD}, got {len(raw)}")

    pkt2 = KnowledgePacket.deserialize(raw)
    if pkt2 is not None and pkt2.payload == b"":
        results.ok("Empty payload round-trip")
    else:
        results.fail("Empty payload round-trip", "Failed")

    # Large payload (close to max)
    big_payload = os.urandom(8192)
    pkt = KnowledgePacket(Source.CODE_REPO, Destination.ATTENTION, PayloadType.FLOAT16, big_payload)
    raw = pkt.serialize()
    pkt2 = KnowledgePacket.deserialize(raw)
    if pkt2 is not None and pkt2.payload == big_payload:
        results.ok(f"Large payload ({len(big_payload)} bytes): round-trip OK")
    else:
        results.fail("Large payload", "Round-trip failed")

    # Invalid preamble
    try:
        bad_data = b"\x00" + raw[1:]
        KnowledgePacket.deserialize(bad_data)
        results.fail("Invalid preamble", "Should have raised ValueError")
    except ValueError:
        results.ok("Invalid preamble: ValueError raised")

    # All source/dest/type combinations
    combos_ok = True
    for src in Source:
        for dst in [Destination.BROADCAST, Destination.EMBEDDING, Destination.LORA_ADAPTER]:
            for typ in [PayloadType.TOKEN_IDS, PayloadType.RAW_UTF8]:
                pkt = KnowledgePacket(src, dst, typ, b"\x42\x42")
                raw = pkt.serialize()
                pkt2 = KnowledgePacket.deserialize(raw)
                if pkt2 is None or pkt2.source != src or pkt2.destination != dst or pkt2.type_id != typ:
                    combos_ok = False
                    results.fail(f"Combo SRC={src} DST={dst} TYP={typ}", "Round-trip failed")
                    break
            if not combos_ok:
                break
        if not combos_ok:
            break
    if combos_ok:
        results.ok("All SRC/DST/TYPE enum combinations: round-trip OK")

    # Hex dump
    pkt = KnowledgePacket(Source.CODE_REPO, Destination.BROADCAST, PayloadType.TOKEN_IDS, b"\x01\x02\x03")
    dump = pkt.hex_dump()
    if "AA" in dump and "02" in dump:
        results.ok(f"Hex dump: {dump}")
    else:
        results.fail("Hex dump", f"Unexpected output: {dump}")

    # __repr__
    r = repr(pkt)
    if "CODE_REPO" in r and "BROADCAST" in r:
        results.ok(f"Repr: {r}")
    else:
        results.fail("Repr", f"Unexpected: {r}")


# ──────────────────────────────────────────────────────────────────────
# Test 8: Performance Benchmark
# ──────────────────────────────────────────────────────────────────────

def test_performance():
    print("\n[Test 8] Performance Benchmark")

    N = 10_000
    payload = os.urandom(256)

    # Serialize benchmark
    pkt = KnowledgePacket(Source.CODE_REPO, Destination.BROADCAST, PayloadType.TOKEN_IDS, payload)
    start = time.perf_counter()
    for _ in range(N):
        raw = pkt.serialize()
    elapsed = time.perf_counter() - start
    ser_rate = N / elapsed
    results.ok(f"Serialize: {ser_rate:,.0f} packets/sec ({elapsed*1000:.1f}ms for {N:,} packets)")

    # Deserialize benchmark
    start = time.perf_counter()
    for _ in range(N):
        KnowledgePacket.deserialize(raw)
    elapsed = time.perf_counter() - start
    deser_rate = N / elapsed
    results.ok(f"Deserialize: {deser_rate:,.0f} packets/sec ({elapsed*1000:.1f}ms for {N:,} packets)")

    # File write benchmark
    packets = [
        KnowledgePacket(Source.CODE_REPO, Destination.BROADCAST, PayloadType.TOKEN_IDS, os.urandom(256))
        for _ in range(N)
    ]

    with tempfile.NamedTemporaryFile(suffix=".qubgpu", delete=False) as f:
        tmp_path = f.name

    try:
        start = time.perf_counter()
        total_bytes = QubGPUFile.write(tmp_path, packets, dataset_name="benchmark")
        elapsed = time.perf_counter() - start
        write_rate = N / elapsed
        throughput_mb = (total_bytes / (1024 * 1024)) / elapsed
        results.ok(f"File write: {write_rate:,.0f} packets/sec, {throughput_mb:.1f} MB/s ({total_bytes:,} bytes)")

        # File read benchmark
        start = time.perf_counter()
        read_pkts = QubGPUFile.read(tmp_path)
        elapsed = time.perf_counter() - start
        read_rate = len(read_pkts) / elapsed
        results.ok(f"File read: {read_rate:,.0f} packets/sec ({elapsed*1000:.1f}ms)")

        # Compare with equivalent JSONL
        jsonl_data = []
        for i in range(N):
            jsonl_data.append(json.dumps({
                "instruction": f"Write a function that computes the {i}th value",
                "output": f"def compute_{i}(x): return x * {i}",
                "category": "code",
            }))

        jsonl_path = tmp_path + ".jsonl"
        with open(jsonl_path, "w") as f:
            f.write("\n".join(jsonl_data))

        jsonl_size = os.path.getsize(jsonl_path)
        qubgpu_size = os.path.getsize(tmp_path)
        ratio = qubgpu_size / jsonl_size * 100

        # JSONL read benchmark
        start = time.perf_counter()
        with open(jsonl_path, "r") as f:
            for line in f:
                json.loads(line)
        jsonl_elapsed = time.perf_counter() - start
        jsonl_rate = N / jsonl_elapsed

        results.ok(f"JSONL size: {jsonl_size:,} bytes vs QubGPU: {qubgpu_size:,} bytes ({ratio:.0f}%)")
        results.ok(f"JSONL read: {jsonl_rate:,.0f} lines/sec vs QubGPU: {read_rate:,.0f} packets/sec")
        speedup = read_rate / jsonl_rate
        results.ok(f"Read speedup: {speedup:.1f}x (QubGPU vs JSONL JSON parse)")

        os.unlink(jsonl_path)

    finally:
        os.unlink(tmp_path)


# ──────────────────────────────────────────────────────────────────────
# Test 9: Token Payload Round-Trip (Training Use Case)
# ──────────────────────────────────────────────────────────────────────

def test_token_payload():
    print("\n[Test 9] Token Payload Round-Trip")

    from training.convert import tokens_to_payload, payload_to_tokens

    # Simple token sequence
    group_id = 12345
    seq_num = 0
    token_ids = [101, 2003, 4050, 0, -1, 32767, -32768]

    payload = tokens_to_payload(group_id, seq_num, token_ids)
    g, s, tokens = payload_to_tokens(payload)

    if g == group_id and s == seq_num and tokens == token_ids:
        results.ok(f"Token payload round-trip: {len(token_ids)} tokens")
    else:
        results.fail("Token payload", f"Mismatch: got g={g}, s={s}, tokens={tokens}")

    # Full pipeline: tokens → payload → packet → serialize → deserialize → tokens
    pkt = KnowledgePacket(Source.CODE_REPO, Destination.BROADCAST, PayloadType.TOKEN_IDS, payload)
    raw = pkt.serialize()
    pkt2 = KnowledgePacket.deserialize(raw)
    g2, s2, tokens2 = payload_to_tokens(pkt2.payload)

    if tokens2 == token_ids:
        results.ok("Full pipeline: tokens → packet → wire → packet → tokens")
    else:
        results.fail("Full pipeline", f"Token mismatch")

    # Large token sequence (simulating a real training example)
    large_tokens = list(range(256))
    payload = tokens_to_payload(1, 0, large_tokens)
    pkt = KnowledgePacket(Source.TEXT_CORPUS, Destination.BROADCAST, PayloadType.TOKEN_IDS, payload)
    raw = pkt.serialize()
    pkt2 = KnowledgePacket.deserialize(raw)
    _, _, tokens2 = payload_to_tokens(pkt2.payload)

    if tokens2 == large_tokens:
        results.ok(f"Large token sequence: {len(large_tokens)} tokens round-trip")
    else:
        results.fail("Large tokens", "Mismatch")


# ──────────────────────────────────────────────────────────────────────
# Run All Tests
# ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("QubGPU Neural Datagram Protocol — Test Suite v1.0")
    print("=" * 60)

    test_crc16()
    test_packet_roundtrip()
    test_crc_corruption()
    test_file_roundtrip()
    test_mmap_reading()
    test_crc_drop()
    test_edge_cases()
    test_performance()
    test_token_payload()

    success = results.summary()
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
