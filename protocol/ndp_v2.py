"""
QubGPU NDP v2 — Neural Router Protocol with Direct Weight Injection

Architecture inspired by physical network routers:
  - Data is encapsulated in layered protocol headers (like OSI model)
  - Each layer targets a specific GPU processing stage
  - Headers enable zero-parse forwarding to the right weight matrix
  - Knowledge is "injected" directly into model weights without backpropagation

Protocol Stack (Bottom-up, like OSI):
  ┌────────────────────────────────────────────────────────────┐
  │ L5 — KNOWLEDGE LAYER    : Semantic intent (fact/skill)     │
  │ L4 — TENSOR LAYER       : GPU-native tensor format         │
  │ L3 — ROUTING LAYER      : Target layer.neuron.weight addr  │
  │ L2 — ENCAPSULATION LAYER: Memory alignment & fragmentation │
  │ L1 — TRANSPORT LAYER    : CRC + flow control               │
  └────────────────────────────────────────────────────────────┘

Like a router:
  - Router receives IP packet → strips L2 → reads L3 dest → forwards
  - NDP v2 receives knowledge → strips transport → reads routing → injects

Packet Wire Format (variable, header first):
  [0xBB]           1B   Preamble v2
  [VERSION]        1B   Protocol version (0x02)
  [FLAGS]          1B   Fragmentation, priority, injection mode
  [TOTAL_LEN]      4B   Total packet length (uint32 big-endian)
  --- L1 Transport Header ---
  [SEQ_NUM]        4B   Sequence number for reassembly
  [FRAG_ID]        2B   Fragment ID (for large tensors)
  [FRAG_TOTAL]     2B   Total fragments
  --- L2 Encapsulation Header ---
  [ALIGN]          1B   Memory alignment requirement (2^N bytes)
  [DTYPE]          1B   Data type code (FP32/FP16/INT8/BF16/etc)
  [TENSOR_DIMS]    1B   Number of dimensions (0-8)
  [DIM_SIZES]     var   N × 4B dimension sizes
  --- L3 Routing Header ---
  [TARGET_LAYER]   2B   Destination transformer layer index
  [TARGET_MODULE]  1B   Module type (QKV/FFN/EMBED/HEAD/LORA)
  [TARGET_PARAM]   1B   Parameter type (WEIGHT/BIAS/SCALE)
  [NEURON_START]   4B   Start neuron index
  [NEURON_COUNT]   4B   Number of neurons to modify
  --- L4 Tensor Data ---
  [PAYLOAD]       var   Raw tensor bytes (aligned per ALIGN field)
  --- L5 Knowledge Metadata ---
  [INJECT_METHOD]  1B   Method code (OVERWRITE/BLEND/ROME/RANK1)
  [BLEND_ALPHA]    4B   Float32 blend factor
  [IMPORTANCE]     4B   Float32 importance score
  [KNOWLEDGE_HASH] 8B   FNV-1a hash of the knowledge being encoded
  --- Trailer ---
  [CRC32]          4B   CRC-32 over entire packet

Total fixed overhead: 7 (preamble) + 8 (L1) + 3+var (L2) + 12 (L3) + 17 (L5) + 4 (CRC) = 51+ bytes
"""

import struct
import hashlib
import time
import numpy as np
from enum import IntEnum
from dataclasses import dataclass, field
from typing import Optional, Iterator, List, Tuple

# ──────────────────────────────────────────────────────────────────────
# Try C-accelerated CRC-32
# ──────────────────────────────────────────────────────────────────────
try:
    import crcmod as _crcmod
    _crc32_func = _crcmod.predefined.mkCrcFun('crc-32')
    def crc32(data: bytes) -> int:
        return _crc32_func(data)
except ImportError:
    import binascii
    def crc32(data: bytes) -> int:
        return binascii.crc32(data) & 0xFFFFFFFF


# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
PREAMBLE_V2 = 0xBB
PROTOCOL_VERSION = 0x02
MAX_PACKET_SIZE = 2**32 - 1  # 4GB theoretical max

# GPU Memory alignment constants (match CUDA requirements)
ALIGN_WARP = 128       # 128-byte cacheline (32 threads × 4 bytes)
ALIGN_TENSOR_CORE = 64 # Tensor Core fragment alignment
ALIGN_DEFAULT = 16     # Minimum GPU alignment


# ──────────────────────────────────────────────────────────────────────
# L2 — Data Type Codes (match GPU hardware formats)
# ──────────────────────────────────────────────────────────────────────
class DType(IntEnum):
    """GPU-native data types matching CUDA/Tensor Core formats."""
    FP32 = 0x01     # IEEE 754 single (standard weights)
    FP16 = 0x02     # IEEE 754 half (fast inference)
    BF16 = 0x03     # Brain float16 (training stability)
    TF32 = 0x04     # TensorFloat-32 (Ampere+ Tensor Cores)
    INT8 = 0x05     # 8-bit integer (quantized inference)
    INT4 = 0x06     # 4-bit integer (GPTQ/AWQ quantization)
    FP8_E4M3 = 0x07 # FP8 e4m3 (Hopper+ training)
    FP8_E5M2 = 0x08 # FP8 e5m2 (Hopper+ inference)
    UINT8 = 0x09    # Unsigned byte (raw data)
    TOKEN_IDS = 0x0A # Token IDs (uint32)
    EMBEDDING = 0x0B # Pre-computed embeddings (FP32)

    @property
    def byte_size(self) -> int:
        """Bytes per element for this dtype."""
        return {
            DType.FP32: 4, DType.FP16: 2, DType.BF16: 2,
            DType.TF32: 4, DType.INT8: 1, DType.INT4: 1,  # INT4 packed 2 per byte
            DType.FP8_E4M3: 1, DType.FP8_E5M2: 1,
            DType.UINT8: 1, DType.TOKEN_IDS: 4, DType.EMBEDDING: 4,
        }[self]

    @property
    def numpy_dtype(self):
        """Corresponding numpy dtype for CPU-side operations."""
        return {
            DType.FP32: np.float32, DType.FP16: np.float16,
            DType.BF16: np.float32,  # numpy uses float32 for bfloat16 compat
            DType.TF32: np.float32, DType.INT8: np.int8,
            DType.INT4: np.int8,  # packed
            DType.FP8_E4M3: np.uint8, DType.FP8_E5M2: np.uint8,
            DType.UINT8: np.uint8, DType.TOKEN_IDS: np.uint32,
            DType.EMBEDDING: np.float32,
        }[self]


# ──────────────────────────────────────────────────────────────────────
# L3 — Routing Targets (like CAM table entries in router)
# ──────────────────────────────────────────────────────────────────────
class TargetModule(IntEnum):
    """Target module in transformer architecture.
    Like a router's output port — tells the packet WHERE to go."""
    EMBEDDING = 0x01       # Token/position embedding layer
    Q_PROJ = 0x02          # Query projection (attention)
    K_PROJ = 0x03          # Key projection (attention)
    V_PROJ = 0x04          # Value projection (attention)
    O_PROJ = 0x05          # Output projection (attention)
    GATE_PROJ = 0x06       # FFN gate projection
    UP_PROJ = 0x07         # FFN up projection
    DOWN_PROJ = 0x08       # FFN down projection
    LM_HEAD = 0x09         # Language model output head
    LAYERNORM = 0x0A       # Layer normalization
    LORA_A = 0x0B          # LoRA low-rank A matrix
    LORA_B = 0x0C          # LoRA low-rank B matrix
    KV_CACHE = 0x0D        # Key-Value cache (for instant memory)
    ASSOCIATIVE_MEM = 0x0E # External associative memory bank


class ParamType(IntEnum):
    """Which parameter within a module to modify."""
    WEIGHT = 0x01
    BIAS = 0x02
    SCALE = 0x03   # LayerNorm scale
    OFFSET = 0x04  # LayerNorm offset


class InjectMethod(IntEnum):
    """How to inject knowledge into the weight matrix.
    Like packet forwarding actions in a router:
    OVERWRITE = replace route, BLEND = load balance, ROME = surgical edit."""
    OVERWRITE = 0x01  # Direct replacement: W[i:j] = new_values
    BLEND = 0x02      # Weighted merge: W[i:j] = α*W[i:j] + (1-α)*new
    RANK1_UPDATE = 0x03  # ROME-style: W += Δ (rank-1 outer product)
    ACCUMULATE = 0x04    # Add to existing: W[i:j] += new_values
    IMPRINT = 0x05       # Weight imprinting: W[k,:] = normalized(embedding)
    HOPFIELD_STORE = 0x06  # Store in associative memory bank


# ──────────────────────────────────────────────────────────────────────
# Packet Flags
# ──────────────────────────────────────────────────────────────────────
FLAG_FRAGMENT = 0x01       # Packet is part of a fragmented tensor
FLAG_LAST_FRAG = 0x02      # Last fragment in sequence
FLAG_HIGH_PRIORITY = 0x04  # Priority processing (bypass queue)
FLAG_INJECT = 0x08         # Direct injection mode (skip training)
FLAG_COMPRESSED = 0x10     # Payload is compressed
FLAG_ENCRYPTED = 0x20      # Payload is encrypted
FLAG_BATCH = 0x40          # Multiple operations batched


# ──────────────────────────────────────────────────────────────────────
# FNV-1a 64-bit hash (for knowledge deduplication)
# ──────────────────────────────────────────────────────────────────────
def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


# ══════════════════════════════════════════════════════════════════════
# NDP v2 Packet
# ══════════════════════════════════════════════════════════════════════

@dataclass
class NDPv2Packet:
    """NDP v2 Knowledge Packet with full router-style encapsulation.

    Like a network packet going through a router:
      Input data → encapsulate in headers → route to correct weight matrix → inject

    The GPU processes this in a pipeline:
      1. L1 Transport: CRC verify, reassemble fragments
      2. L2 Encapsulation: Decode tensor format, verify alignment
      3. L3 Routing: Look up target layer/module/neuron (like CAM lookup)
      4. L4 Tensor: Extract raw GPU-native data
      5. L5 Knowledge: Apply injection method to model weights
    """
    # L2 — Encapsulation
    dtype: int = DType.FP32
    tensor_shape: tuple = ()     # e.g., (768,) or (64, 768)
    alignment: int = ALIGN_WARP  # Memory alignment (2^N)

    # L3 — Routing
    target_layer: int = 0        # Transformer layer index
    target_module: int = TargetModule.EMBEDDING
    target_param: int = ParamType.WEIGHT
    neuron_start: int = 0        # Start index in weight matrix
    neuron_count: int = 0        # How many neurons to modify

    # L4 — Tensor Data
    payload: bytes = b""         # Raw tensor bytes

    # L5 — Knowledge Metadata
    inject_method: int = InjectMethod.OVERWRITE
    blend_alpha: float = 0.5     # Blend factor for BLEND method
    importance: float = 1.0      # Importance score (for priority scheduling)
    knowledge_hash: int = 0      # FNV-1a of the knowledge content

    # L1 — Transport
    seq_num: int = 0
    frag_id: int = 0
    frag_total: int = 1
    flags: int = 0

    @property
    def total_size(self) -> int:
        """Total serialized packet size."""
        dims_size = len(self.tensor_shape) * 4  # Each dim is uint32
        return (
            7 +              # Preamble + version + flags + total_len
            8 +              # L1 transport header
            3 + dims_size +  # L2 encapsulation header
            12 +             # L3 routing header
            len(self.payload) +  # L4 tensor data
            17 +             # L5 knowledge metadata
            4                # CRC-32 trailer
        )

    def serialize(self) -> bytes:
        """Serialize packet to binary wire format with full encapsulation."""
        dims_size = len(self.tensor_shape) * 4
        total_len = self.total_size

        # Alignment exponent (log2)
        align_exp = 0
        a = self.alignment
        while a > 1:
            align_exp += 1
            a >>= 1

        parts = []

        # === Preamble (3 bytes) ===
        parts.append(struct.pack(">BBB", PREAMBLE_V2, PROTOCOL_VERSION, self.flags))

        # === Total Length (4 bytes) ===
        parts.append(struct.pack(">I", total_len))

        # === L1 Transport Header (8 bytes) ===
        parts.append(struct.pack(">IHH",
            self.seq_num,
            self.frag_id,
            self.frag_total,
        ))

        # === L2 Encapsulation Header (3 + dims_size bytes) ===
        parts.append(struct.pack(">BBB",
            align_exp,
            self.dtype & 0xFF,
            len(self.tensor_shape) & 0xFF,
        ))
        for dim in self.tensor_shape:
            parts.append(struct.pack(">I", dim))

        # === L3 Routing Header (12 bytes) ===
        parts.append(struct.pack(">HBBII",
            self.target_layer,
            self.target_module & 0xFF,
            self.target_param & 0xFF,
            self.neuron_start,
            self.neuron_count,
        ))

        # === L4 Tensor Payload ===
        parts.append(self.payload)

        # === L5 Knowledge Metadata (17 bytes) ===
        parts.append(struct.pack(">BffQ",
            self.inject_method & 0xFF,
            self.blend_alpha,
            self.importance,
            self.knowledge_hash,
        ))

        # Compute CRC-32 over everything before trailer
        data = b"".join(parts)
        checksum = crc32(data)
        parts.append(struct.pack(">I", checksum))

        return data + struct.pack(">I", checksum)

    @classmethod
    def deserialize(cls, buffer: bytes, offset: int = 0) -> Optional["NDPv2Packet"]:
        """Deserialize packet from binary buffer.
        Returns None on CRC failure (drop semantics like UDP)."""
        pos = offset

        # Preamble check
        if len(buffer) - pos < 7:
            raise ValueError("Buffer too small for preamble")

        preamble, version, flags = struct.unpack_from(">BBB", buffer, pos)
        pos += 3

        if preamble != PREAMBLE_V2:
            raise ValueError(f"Invalid v2 preamble: 0x{preamble:02X} (expected 0xBB)")
        if version != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported version: 0x{version:02X}")

        total_len = struct.unpack_from(">I", buffer, pos)[0]
        pos += 4

        if len(buffer) - offset < total_len:
            raise ValueError(f"Buffer too small: need {total_len}, have {len(buffer) - offset}")

        # L1 Transport
        seq_num, frag_id, frag_total = struct.unpack_from(">IHH", buffer, pos)
        pos += 8

        # L2 Encapsulation
        align_exp, dtype_code, n_dims = struct.unpack_from(">BBB", buffer, pos)
        pos += 3
        alignment = 1 << align_exp

        tensor_shape = []
        for _ in range(n_dims):
            dim = struct.unpack_from(">I", buffer, pos)[0]
            tensor_shape.append(dim)
            pos += 4

        # L3 Routing
        target_layer, target_module, target_param, neuron_start, neuron_count = \
            struct.unpack_from(">HBBII", buffer, pos)
        pos += 12

        # L4 Tensor Payload — calculate size from total_len minus all headers/trailers
        dims_size = n_dims * 4
        header_overhead = 7 + 8 + 3 + dims_size + 12
        trailer_overhead = 17 + 4  # L5 + CRC32
        payload_size = total_len - header_overhead - trailer_overhead
        payload = buffer[pos:pos + payload_size]
        pos += payload_size

        # L5 Knowledge Metadata
        inject_method = struct.unpack_from(">B", buffer, pos)[0]
        pos += 1
        blend_alpha, importance = struct.unpack_from(">ff", buffer, pos)
        pos += 8
        knowledge_hash = struct.unpack_from(">Q", buffer, pos)[0]
        pos += 8

        # CRC-32 verification
        crc_stored = struct.unpack_from(">I", buffer, pos)[0]
        crc_computed = crc32(buffer[offset:offset + total_len - 4])

        if crc_stored != crc_computed:
            return None  # Drop — UDP semantics

        return cls(
            dtype=dtype_code,
            tensor_shape=tuple(tensor_shape),
            alignment=alignment,
            target_layer=target_layer,
            target_module=target_module,
            target_param=target_param,
            neuron_start=neuron_start,
            neuron_count=neuron_count,
            payload=payload,
            inject_method=inject_method,
            blend_alpha=blend_alpha,
            importance=importance,
            knowledge_hash=knowledge_hash,
            seq_num=seq_num,
            frag_id=frag_id,
            frag_total=frag_total,
            flags=flags,
        )

    def hex_dump(self, max_payload: int = 32) -> str:
        """Human-readable hex dump with layer annotations."""
        raw = self.serialize()
        lines = []
        lines.append(f"NDP v2 Packet — {len(raw)} bytes total")
        lines.append(f"  [Preamble ] {raw[0]:02X} {raw[1]:02X} {raw[2]:02X}")
        lines.append(f"  [TotalLen ] {' '.join(f'{b:02X}' for b in raw[3:7])}")
        lines.append(f"  [L1 Trans ] {' '.join(f'{b:02X}' for b in raw[7:15])}")
        l2_end = 18 + len(self.tensor_shape) * 4
        lines.append(f"  [L2 Encap ] {' '.join(f'{b:02X}' for b in raw[15:l2_end])}")
        l3_end = l2_end + 12
        lines.append(f"  [L3 Route ] {' '.join(f'{b:02X}' for b in raw[l2_end:l3_end])}")
        payload_end = l3_end + len(self.payload)
        payload_hex = ' '.join(f'{b:02X}' for b in raw[l3_end:min(l3_end + max_payload, payload_end)])
        if len(self.payload) > max_payload:
            payload_hex += f' ... ({len(self.payload)} bytes)'
        lines.append(f"  [L4 Data  ] {payload_hex}")
        l5_start = payload_end
        lines.append(f"  [L5 Know  ] {' '.join(f'{b:02X}' for b in raw[l5_start:l5_start+17])}")
        lines.append(f"  [CRC-32   ] {' '.join(f'{b:02X}' for b in raw[-4:])}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        mod = TargetModule(self.target_module).name if self.target_module in TargetModule._value2member_map_ else f"0x{self.target_module:02X}"
        dt = DType(self.dtype).name if self.dtype in DType._value2member_map_ else f"0x{self.dtype:02X}"
        inj = InjectMethod(self.inject_method).name if self.inject_method in InjectMethod._value2member_map_ else f"0x{self.inject_method:02X}"
        return (
            f"NDPv2(L{self.target_layer}.{mod}, {dt} {list(self.tensor_shape)}, "
            f"neurons={self.neuron_start}:{self.neuron_start+self.neuron_count}, "
            f"inject={inj}, payload={len(self.payload)}B)"
        )


# ══════════════════════════════════════════════════════════════════════
# Tensor Encoder — Converts data to GPU-native format
# ══════════════════════════════════════════════════════════════════════

class TensorEncoder:
    """Encodes various data types into GPU-native tensor format.

    Like a router's line card that converts between media types:
      Ethernet → internal crossbar format → output Ethernet

    This converts:
      Text → token embeddings → GPU-aligned tensor bytes
      Image → pixel tensor → GPU-aligned tensor bytes
      Audio → spectrogram → GPU-aligned tensor bytes
    """

    @staticmethod
    def encode_numpy(arr: np.ndarray, dtype: DType = DType.FP32,
                     align: int = ALIGN_WARP) -> Tuple[bytes, tuple]:
        """Convert numpy array to GPU-aligned bytes.

        Returns (aligned_bytes, original_shape).

        Alignment ensures the tensor starts at a CUDA-friendly boundary:
        - 128 bytes = warp-coalesced access (32 threads × 4 bytes)
        - 64 bytes = Tensor Core fragment alignment
        """
        target_np = dtype.numpy_dtype
        if arr.dtype != target_np:
            arr = arr.astype(target_np)

        raw = arr.tobytes()

        # Pad to alignment boundary
        pad_needed = (align - (len(raw) % align)) % align
        if pad_needed:
            raw += b'\x00' * pad_needed

        return raw, arr.shape

    @staticmethod
    def decode_numpy(data: bytes, shape: tuple, dtype: DType = DType.FP32) -> np.ndarray:
        """Decode GPU-aligned bytes back to numpy array."""
        target_np = dtype.numpy_dtype
        total_elements = 1
        for d in shape:
            total_elements *= d
        byte_count = total_elements * dtype.byte_size
        return np.frombuffer(data[:byte_count], dtype=target_np).reshape(shape)

    @staticmethod
    def text_to_embedding_packets(text: str, tokenizer, model,
                                   target_layer: int = 0,
                                   inject_method: int = InjectMethod.HOPFIELD_STORE,
                                   seq_start: int = 0) -> List[NDPv2Packet]:
        """Convert text to NDP v2 packets containing embeddings.

        This is the "instant learning" path:
          text → tokenize → embed → encapsulate → inject into associative memory

        Instead of training for hours:
          1. Tokenize the text
          2. Run through model's embedding layer (forward pass only)
          3. Store the contextualized embeddings in associative memory
          4. At inference, the model retrieves these via attention
        """
        import torch

        tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
        input_ids = tokens["input_ids"]

        # Get embeddings through model layers up to target_layer
        with torch.no_grad():
            if hasattr(model, 'model'):
                embed = model.model.embed_tokens(input_ids.to(model.device))
            elif hasattr(model, 'transformer'):
                embed = model.transformer.wte(input_ids.to(model.device))
            else:
                embed = model.get_input_embeddings()(input_ids.to(model.device))

            # Optionally pass through transformer layers for contextualization
            hidden = embed
            layers = None
            if hasattr(model, 'model') and hasattr(model.model, 'layers'):
                layers = model.model.layers
            elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
                layers = model.transformer.h

            if layers and target_layer > 0:
                for i, layer in enumerate(layers):
                    if i >= target_layer:
                        break
                    hidden = layer(hidden)[0]

        # Convert to numpy and create packets
        hidden_np = hidden.cpu().float().numpy().squeeze(0)  # (seq_len, hidden_dim)
        knowledge_bytes = text.encode('utf-8')
        khash = fnv1a_64(knowledge_bytes)

        packets = []
        for i in range(hidden_np.shape[0]):
            row = hidden_np[i]  # (hidden_dim,)
            payload, shape = TensorEncoder.encode_numpy(row, DType.FP32)

            pkt = NDPv2Packet(
                dtype=DType.FP32,
                tensor_shape=shape,
                alignment=ALIGN_WARP,
                target_layer=target_layer,
                target_module=TargetModule.ASSOCIATIVE_MEM,
                target_param=ParamType.WEIGHT,
                neuron_start=i,
                neuron_count=1,
                payload=payload,
                inject_method=inject_method,
                blend_alpha=1.0,
                importance=1.0,
                knowledge_hash=khash,
                seq_num=seq_start + i,
                frag_id=0,
                frag_total=1,
                flags=FLAG_INJECT,
            )
            packets.append(pkt)

        return packets

    @staticmethod
    def image_to_packets(image_array: np.ndarray,
                         target_layer: int = 0,
                         inject_method: int = InjectMethod.HOPFIELD_STORE,
                         seq_start: int = 0) -> List[NDPv2Packet]:
        """Convert image data to NDP v2 packets.

        Image is split into patches (like Vision Transformer),
        each patch becomes a separate packet for parallel injection.
        """
        if image_array.ndim == 2:
            image_array = image_array[:, :, np.newaxis]

        h, w, c = image_array.shape
        # Patch size 16×16 (standard ViT patch)
        patch_size = 16
        patches = []
        for y in range(0, h - patch_size + 1, patch_size):
            for x in range(0, w - patch_size + 1, patch_size):
                patch = image_array[y:y+patch_size, x:x+patch_size, :]
                patches.append(patch.flatten().astype(np.float32))

        khash = fnv1a_64(image_array.tobytes()[:1024])  # Hash first 1KB

        packets = []
        for i, patch in enumerate(patches):
            payload, shape = TensorEncoder.encode_numpy(patch, DType.FP16)
            pkt = NDPv2Packet(
                dtype=DType.FP16,
                tensor_shape=(patch_size, patch_size, c),
                alignment=ALIGN_TENSOR_CORE,
                target_layer=target_layer,
                target_module=TargetModule.ASSOCIATIVE_MEM,
                target_param=ParamType.WEIGHT,
                neuron_start=i,
                neuron_count=1,
                payload=payload,
                inject_method=inject_method,
                blend_alpha=1.0,
                importance=1.0,
                knowledge_hash=khash,
                seq_num=seq_start + i,
                frag_id=0,
                frag_total=1,
                flags=FLAG_INJECT,
            )
            packets.append(pkt)

        return packets

    @staticmethod
    def weight_delta_to_packets(delta: np.ndarray,
                                 target_layer: int,
                                 target_module: int,
                                 neuron_start: int = 0,
                                 inject_method: int = InjectMethod.RANK1_UPDATE,
                                 importance: float = 1.0,
                                 max_packet_size: int = 65536) -> List[NDPv2Packet]:
        """Convert a weight delta matrix into fragmented NDP v2 packets.

        For ROME/MEMIT style edits:
          Δ = weight update to inject into specific layer
          Fragmented into chunks that fit GPU cacheline access patterns.
        """
        # Flatten for transmission
        flat = delta.astype(np.float32).flatten()
        bytes_per_elem = 4  # FP32
        max_elements = max_packet_size // bytes_per_elem
        khash = fnv1a_64(flat.tobytes()[:1024])

        packets = []
        total_frags = (len(flat) + max_elements - 1) // max_elements

        for frag_idx in range(total_frags):
            start = frag_idx * max_elements
            end = min(start + max_elements, len(flat))
            chunk = flat[start:end]

            payload, shape = TensorEncoder.encode_numpy(chunk, DType.FP32)

            flags = FLAG_INJECT | FLAG_FRAGMENT
            if frag_idx == total_frags - 1:
                flags |= FLAG_LAST_FRAG

            pkt = NDPv2Packet(
                dtype=DType.FP32,
                tensor_shape=delta.shape,
                alignment=ALIGN_WARP,
                target_layer=target_layer,
                target_module=target_module,
                target_param=ParamType.WEIGHT,
                neuron_start=neuron_start + start,
                neuron_count=end - start,
                payload=payload,
                inject_method=inject_method,
                blend_alpha=1.0,
                importance=importance,
                knowledge_hash=khash,
                seq_num=frag_idx,
                frag_id=frag_idx,
                frag_total=total_frags,
                flags=flags,
            )
            packets.append(pkt)

        return packets


# ══════════════════════════════════════════════════════════════════════
# NDP v2 Container File (.ndpv2)
# ══════════════════════════════════════════════════════════════════════

NDPv2_FILE_MAGIC = b"NDP2"
NDPv2_FILE_VERSION = 0x02


class NDPv2File:
    """Read/write .ndpv2 container files with GPU-optimized layout.

    File layout:
        [8B magic+version] [4B packet_count] [4B flags] [16B reserved]
        [packet_0] [packet_1] ... [packet_N]
        [8B total_bytes] [4B CRC-32 of all packets] [4B EOF marker]
    """

    HEADER_SIZE = 32
    FOOTER_SIZE = 16

    @staticmethod
    def write(filepath: str, packets: List[NDPv2Packet],
              metadata: dict = None) -> int:
        """Write packets to .ndpv2 file. Returns total bytes written."""
        serialized = [p.serialize() for p in packets]

        with open(filepath, 'wb') as f:
            # Header
            f.write(NDPv2_FILE_MAGIC)
            f.write(struct.pack(">H", NDPv2_FILE_VERSION))
            f.write(b'\x00\x00')  # Padding
            f.write(struct.pack(">I", len(packets)))
            f.write(struct.pack(">I", 0))  # Flags
            f.write(b'\x00' * 16)  # Reserved

            # Packets
            all_data = b""
            for s in serialized:
                f.write(s)
                all_data += s

            # Footer
            total_bytes = NDPv2File.HEADER_SIZE + len(all_data) + NDPv2File.FOOTER_SIZE
            f.write(struct.pack(">Q", total_bytes))
            f.write(struct.pack(">I", crc32(all_data)))
            f.write(b"EOF\x00")

        return total_bytes

    @staticmethod
    def read(filepath: str) -> List[NDPv2Packet]:
        """Read all packets from .ndpv2 file."""
        with open(filepath, 'rb') as f:
            data = f.read()

        # Verify magic
        if data[:4] != NDPv2_FILE_MAGIC:
            raise ValueError(f"Invalid file magic: {data[:4]}")

        version = struct.unpack_from(">H", data, 4)[0]
        if version != NDPv2_FILE_VERSION:
            raise ValueError(f"Unsupported file version: {version}")

        packet_count = struct.unpack_from(">I", data, 8)[0]

        packets = []
        pos = NDPv2File.HEADER_SIZE

        for _ in range(packet_count):
            pkt = NDPv2Packet.deserialize(data, pos)
            if pkt is None:
                raise ValueError(f"CRC failure at offset {pos}")
            # Calculate packet size to advance position
            total_len = struct.unpack_from(">I", data, pos + 3)[0]
            pos += total_len
            packets.append(pkt)

        return packets

    @staticmethod
    def info(filepath: str) -> dict:
        """Get file metadata without reading all packets."""
        with open(filepath, 'rb') as f:
            header = f.read(NDPv2File.HEADER_SIZE)
            f.seek(-NDPv2File.FOOTER_SIZE, 2)
            footer = f.read(NDPv2File.FOOTER_SIZE)

        return {
            "magic": header[:4].decode('ascii', errors='replace'),
            "version": struct.unpack_from(">H", header, 4)[0],
            "packet_count": struct.unpack_from(">I", header, 8)[0],
            "total_bytes": struct.unpack_from(">Q", footer, 0)[0],
            "file_crc32": struct.unpack_from(">I", footer, 8)[0],
        }
