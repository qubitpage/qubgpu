"""
QubGPU Neural Datagram Protocol (NDP) — Core Library

Binary packet format for GPU-accelerated neural network training.
6-byte fixed header + variable payload + 2-byte CRC-16 trailer.

Packet layout:
    [0xAA] [SRC] [DST] [TYP] [LEN_HI] [LEN_LO] [PAYLOAD...] [CRC_HI] [CRC_LO]
"""

import struct
import mmap
import os
import time
import hashlib
from enum import IntEnum
from dataclasses import dataclass, field
from typing import Optional, Iterator

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

PREAMBLE = 0xAA
HEADER_SIZE = 6
CRC_SIZE = 2
OVERHEAD = HEADER_SIZE + CRC_SIZE  # 8 bytes

FILE_MAGIC = b"QGPU"
FILE_HEADER_SIZE = 32
FILE_FOOTER_SIZE = 16
FILE_VERSION = 0x01

MAX_PAYLOAD = 65535  # uint16 max


# ──────────────────────────────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────────────────────────────

class Source(IntEnum):
    UNKNOWN = 0x00
    TEXT_CORPUS = 0x01
    CODE_REPO = 0x02
    IMAGE_DATA = 0x03
    AUDIO_DATA = 0x04
    GRADIENT = 0x05
    SYSTEM_PROMPT = 0x06
    WEIGHT_DELTA = 0x07
    EVALUATION = 0x08


class Destination(IntEnum):
    EMBEDDING = 0x01
    ATTENTION = 0x02
    FFN = 0x03
    OUTPUT_HEAD = 0x04
    LORA_ADAPTER = 0x05
    SKIP = 0xFE
    BROADCAST = 0xFF


class PayloadType(IntEnum):
    TOKEN_IDS = 0x01
    RAW_UTF8 = 0x02
    FLOAT16 = 0x03
    INT8_QUANT = 0x04
    SPARSE_IDX = 0x05
    BFLOAT16 = 0x06


# ──────────────────────────────────────────────────────────────────────
# CRC-16/CCITT (polynomial 0x1021, init 0xFFFF)
# ──────────────────────────────────────────────────────────────────────

# Try to use C-accelerated CRC via crcmod, fallback to pure Python
try:
    import crcmod as _crcmod
    _crc16_func = _crcmod.predefined.mkCrcFun('crc-ccitt-false')

    def crc16(data: bytes) -> int:
        """Compute CRC-16/CCITT-FALSE over data (C-accelerated)."""
        return _crc16_func(data)

except ImportError:
    _CRC_TABLE = None

    def _build_crc_table():
        global _CRC_TABLE
        table = []
        for i in range(256):
            crc = i << 8
            for _ in range(8):
                if crc & 0x8000:
                    crc = (crc << 1) ^ 0x1021
                else:
                    crc <<= 1
                crc &= 0xFFFF
            table.append(crc)
        _CRC_TABLE = table

    def crc16(data: bytes) -> int:
        """Compute CRC-16/CCITT-FALSE over data (pure Python fallback)."""
        if _CRC_TABLE is None:
            _build_crc_table()
        crc = 0xFFFF
        for byte in data:
            crc = ((_CRC_TABLE[((crc >> 8) ^ byte) & 0xFF]) ^ (crc << 8)) & 0xFFFF
        return crc


# ──────────────────────────────────────────────────────────────────────
# Knowledge Packet
# ──────────────────────────────────────────────────────────────────────

@dataclass
class KnowledgePacket:
    """A single NDP Knowledge Packet.

    Attributes:
        source:      Origin data type (Source enum)
        destination: Target neural layer (Destination enum)
        type_id:     Payload encoding (PayloadType enum)
        payload:     Raw payload bytes
    """
    source: int
    destination: int
    type_id: int
    payload: bytes

    @property
    def total_size(self) -> int:
        return OVERHEAD + len(self.payload)

    def serialize(self) -> bytes:
        """Serialize packet to binary wire format."""
        if len(self.payload) > MAX_PAYLOAD:
            raise ValueError(f"Payload too large: {len(self.payload)} > {MAX_PAYLOAD}")

        header = struct.pack(
            ">BBBBH",
            PREAMBLE,
            self.source & 0xFF,
            self.destination & 0xFF,
            self.type_id & 0xFF,
            len(self.payload),
        )
        data = header + self.payload
        checksum = crc16(data)
        return data + struct.pack(">H", checksum)

    @classmethod
    def deserialize(cls, buffer: bytes, offset: int = 0) -> Optional["KnowledgePacket"]:
        """Deserialize a packet from binary buffer.

        Returns None if CRC validation fails (UDP drop semantics).
        Raises ValueError on invalid preamble.
        """
        if len(buffer) - offset < HEADER_SIZE:
            raise ValueError("Buffer too small for header")

        pre, src, dst, typ, length = struct.unpack_from(">BBBBH", buffer, offset)

        if pre != PREAMBLE:
            raise ValueError(f"Invalid preamble: 0x{pre:02X} (expected 0xAA)")

        packet_end = offset + HEADER_SIZE + length + CRC_SIZE
        if len(buffer) < packet_end:
            raise ValueError(
                f"Buffer too small: need {packet_end} bytes, have {len(buffer)}"
            )

        payload = buffer[offset + HEADER_SIZE : offset + HEADER_SIZE + length]

        # CRC validation
        crc_stored = struct.unpack_from(">H", buffer, offset + HEADER_SIZE + length)[0]
        crc_computed = crc16(buffer[offset : offset + HEADER_SIZE + length])

        if crc_stored != crc_computed:
            return None  # Drop packet — UDP semantics

        return cls(
            source=src,
            destination=dst,
            type_id=typ,
            payload=payload,
        )

    @classmethod
    def packet_size_at(cls, buffer: bytes, offset: int) -> int:
        """Read the total packet size from buffer without full deserialize."""
        if len(buffer) - offset < HEADER_SIZE:
            raise ValueError("Buffer too small for header")
        length = struct.unpack_from(">H", buffer, offset + 4)[0]
        return HEADER_SIZE + length + CRC_SIZE

    def hex_dump(self, max_payload: int = 32) -> str:
        """Human-readable hex dump of the packet."""
        raw = self.serialize()
        header_hex = " ".join(f"{b:02X}" for b in raw[:HEADER_SIZE])
        payload_bytes = raw[HEADER_SIZE:-CRC_SIZE]
        if len(payload_bytes) > max_payload:
            payload_hex = (
                " ".join(f"{b:02X}" for b in payload_bytes[:max_payload]) + " ..."
            )
        else:
            payload_hex = " ".join(f"{b:02X}" for b in payload_bytes)
        crc_hex = " ".join(f"{b:02X}" for b in raw[-CRC_SIZE:])
        return f"[{header_hex}] [{payload_hex}] [{crc_hex}]"

    def __repr__(self) -> str:
        src_name = Source(self.source).name if self.source in Source._value2member_map_ else f"0x{self.source:02X}"
        dst_name = Destination(self.destination).name if self.destination in Destination._value2member_map_ else f"0x{self.destination:02X}"
        typ_name = PayloadType(self.type_id).name if self.type_id in PayloadType._value2member_map_ else f"0x{self.type_id:02X}"
        return (
            f"KnowledgePacket(src={src_name}, dst={dst_name}, "
            f"type={typ_name}, payload={len(self.payload)}B)"
        )


# ──────────────────────────────────────────────────────────────────────
# .qubgpu Container File
# ──────────────────────────────────────────────────────────────────────

def _fnv1a_64(data: bytes) -> int:
    """FNV-1a 64-bit hash."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class QubGPUFile:
    """Read/write .qubgpu container files.

    File layout:
        [32B header] [packet_0] [packet_1] ... [packet_N] [16B footer]
    """

    @staticmethod
    def write(
        filepath: str,
        packets: list[KnowledgePacket],
        dataset_name: str = "unnamed",
    ) -> int:
        """Write packets to a .qubgpu file. Returns total bytes written."""
        serialized = [p.serialize() for p in packets]
        all_payloads = b"".join(p.payload for p in packets)

        # Source/type bitfields
        src_bits = 0
        typ_bits = 0
        total_payload = 0
        for p in packets:
            src_bits |= 1 << (p.source & 0x07)
            typ_bits |= 1 << (p.type_id & 0x07)
            total_payload += len(p.payload)

        avg_payload = total_payload // max(len(packets), 1)
        timestamp_ms = int(time.time() * 1000)
        name_hash = _fnv1a_64(dataset_name.encode("utf-8"))
        sha_prefix = hashlib.sha256(all_payloads).digest()[:3]

        # File header (32 bytes)
        file_header = struct.pack(
            ">4sBIBBHQQ3s",
            FILE_MAGIC,           # 4B: "QGPU"
            FILE_VERSION,         # 1B: version
            len(packets),         # 4B: packet count
            src_bits & 0xFF,      # 1B: source bitfield
            typ_bits & 0xFF,      # 1B: type bitfield
            avg_payload & 0xFFFF, # 2B: avg payload size
            timestamp_ms,         # 8B: creation timestamp
            name_hash,            # 8B: dataset name hash
            sha_prefix,           # 3B: integrity prefix
        )
        assert len(file_header) == FILE_HEADER_SIZE

        # Write
        body = b"".join(serialized)
        total_size = FILE_HEADER_SIZE + len(body) + FILE_FOOTER_SIZE

        # Compute CRC hash over all packet CRCs for footer
        all_crcs = b""
        for s in serialized:
            all_crcs += s[-CRC_SIZE:]
        integrity_hash = _fnv1a_64(all_crcs)

        # File footer (16 bytes)
        file_footer = struct.pack(
            ">IIQ",
            len(packets),    # 4B: verified packet count
            total_size,      # 4B: total file size
            integrity_hash,  # 8B: CRC integrity hash
        )
        assert len(file_footer) == FILE_FOOTER_SIZE

        with open(filepath, "wb") as f:
            f.write(file_header)
            f.write(body)
            f.write(file_footer)

        return total_size

    @staticmethod
    def read(filepath: str, drop_invalid: bool = True) -> list[KnowledgePacket]:
        """Read all packets from a .qubgpu file.

        Args:
            filepath:     Path to .qubgpu file
            drop_invalid: If True, silently skip CRC-failed packets (UDP semantics).
                         If False, raise on CRC failure.

        Returns:
            List of valid KnowledgePacket objects.
        """
        with open(filepath, "rb") as f:
            data = f.read()

        return QubGPUFile.read_buffer(data, drop_invalid)

    @staticmethod
    def read_buffer(data: bytes, drop_invalid: bool = True) -> list[KnowledgePacket]:
        """Read packets from an in-memory buffer."""
        if len(data) < FILE_HEADER_SIZE + FILE_FOOTER_SIZE:
            raise ValueError("File too small for header + footer")

        # Validate magic
        magic = data[:4]
        if magic != FILE_MAGIC:
            raise ValueError(f"Invalid magic: {magic!r} (expected {FILE_MAGIC!r})")

        version = data[4]
        if version != FILE_VERSION:
            raise ValueError(f"Unsupported version: {version}")

        expected_count = struct.unpack_from(">I", data, 5)[0]

        # Parse packets
        offset = FILE_HEADER_SIZE
        end = len(data) - FILE_FOOTER_SIZE
        packets = []
        dropped = 0

        while offset < end:
            if data[offset] != PREAMBLE:
                raise ValueError(
                    f"Lost sync at offset {offset}: 0x{data[offset]:02X}"
                )

            pkt_size = KnowledgePacket.packet_size_at(data, offset)
            if offset + pkt_size > end:
                raise ValueError(
                    f"Packet at offset {offset} extends beyond data "
                    f"(need {pkt_size}, have {end - offset})"
                )

            packet = KnowledgePacket.deserialize(data, offset)
            if packet is None:
                dropped += 1
                if not drop_invalid:
                    raise ValueError(f"CRC failure at offset {offset}")
            else:
                packets.append(packet)

            offset += pkt_size

        # Validate footer count
        footer_count = struct.unpack_from(">I", data, len(data) - FILE_FOOTER_SIZE)[0]
        if footer_count != expected_count:
            raise ValueError(
                f"Footer count mismatch: header={expected_count}, footer={footer_count}"
            )

        return packets

    @staticmethod
    def read_mmap(filepath: str, drop_invalid: bool = True) -> Iterator[KnowledgePacket]:
        """Memory-mapped packet iterator for large files.

        Yields valid packets one at a time without loading entire file.
        """
        fd = os.open(filepath, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size < FILE_HEADER_SIZE + FILE_FOOTER_SIZE:
                raise ValueError("File too small")

            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            try:
                if mm[:4] != FILE_MAGIC:
                    raise ValueError(f"Invalid magic: {mm[:4]!r}")

                offset = FILE_HEADER_SIZE
                end = size - FILE_FOOTER_SIZE

                while offset < end:
                    if mm[offset] != PREAMBLE:
                        raise ValueError(f"Lost sync at offset {offset}")

                    length = struct.unpack_from(">H", mm, offset + 4)[0]
                    pkt_size = HEADER_SIZE + length + CRC_SIZE

                    if offset + pkt_size > end:
                        break

                    packet = KnowledgePacket.deserialize(mm, offset)
                    if packet is not None:
                        yield packet

                    offset += pkt_size
            finally:
                mm.close()
        finally:
            os.close(fd)

    @staticmethod
    def info(filepath: str) -> dict:
        """Read file header metadata without parsing packets."""
        with open(filepath, "rb") as f:
            header = f.read(FILE_HEADER_SIZE)

        if len(header) < FILE_HEADER_SIZE:
            raise ValueError("File too small for header")

        if header[:4] != FILE_MAGIC:
            raise ValueError(f"Invalid magic: {header[:4]!r}")

        version = header[4]
        packet_count = struct.unpack_from(">I", header, 5)[0]
        src_bits = header[9]
        typ_bits = header[10]
        avg_payload = struct.unpack_from(">H", header, 11)[0]
        timestamp_ms = struct.unpack_from(">Q", header, 13)[0]
        name_hash = struct.unpack_from(">Q", header, 21)[0]
        integrity_prefix = header[29:32]

        sources = [
            Source(i).name for i in range(8) if src_bits & (1 << i) and i in Source._value2member_map_
        ]
        types = [
            PayloadType(i).name for i in range(8) if typ_bits & (1 << i) and i in PayloadType._value2member_map_
        ]

        return {
            "version": version,
            "packet_count": packet_count,
            "sources": sources,
            "payload_types": types,
            "avg_payload_size": avg_payload,
            "created_at": timestamp_ms / 1000.0,
            "dataset_name_hash": f"0x{name_hash:016X}",
            "integrity_prefix": integrity_prefix.hex(),
            "file_size": os.path.getsize(filepath),
        }
