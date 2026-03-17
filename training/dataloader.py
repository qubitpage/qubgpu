"""
QubGPU DataLoader — CUDA-optimized batch loading from .qubgpu files.

Memory-maps .qubgpu files and constructs training batches directly
from NDP Knowledge Packets. Pre-tokenized payloads go straight to
GPU tensors without CPU tokenization.
"""

import os
import struct
import mmap
import random
import time
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader, Sampler

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protocol.qubgpu import (
    KnowledgePacket,
    QubGPUFile,
    Source,
    Destination,
    PayloadType,
    PREAMBLE,
    HEADER_SIZE,
    CRC_SIZE,
    FILE_HEADER_SIZE,
    FILE_FOOTER_SIZE,
    FILE_MAGIC,
    crc16,
)


class QubGPUDataset(Dataset):
    """PyTorch Dataset backed by a .qubgpu file.

    Builds an index of packet groups (training examples) on init,
    then serves individual examples as padded token tensors.
    """

    def __init__(
        self,
        filepath: str,
        max_seq_length: int = 2048,
        pad_token_id: int = 0,
        crc_drop_rate: float = 0.0,
    ):
        """
        Args:
            filepath:       Path to .qubgpu file
            max_seq_length: Maximum sequence length (pad/truncate to this)
            pad_token_id:   Token ID for padding
            crc_drop_rate:  Simulated CRC drop rate (0.0 = no drops, 0.05 = 5%)
        """
        self.filepath = filepath
        self.max_seq_length = max_seq_length
        self.pad_token_id = pad_token_id
        self.crc_drop_rate = crc_drop_rate

        # Memory-map the file
        self._fd = os.open(filepath, os.O_RDONLY)
        self._size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)

        # Validate header
        if self._mm[:4] != FILE_MAGIC:
            raise ValueError(f"Invalid .qubgpu file: {filepath}")

        # Build packet offset index
        self._packet_offsets = []
        self._build_index()

        # Group packets by group_id for training examples
        self._groups = {}
        self._group_keys = []
        self._build_groups()

    def _build_index(self):
        """Scan file and record byte offset of each packet."""
        offset = FILE_HEADER_SIZE
        end = self._size - FILE_FOOTER_SIZE

        while offset < end:
            if self._mm[offset] != PREAMBLE:
                raise ValueError(f"Lost sync at offset {offset}")

            length = struct.unpack_from(">H", self._mm, offset + 4)[0]
            pkt_size = HEADER_SIZE + length + CRC_SIZE

            if offset + pkt_size > end:
                break

            self._packet_offsets.append(offset)
            offset += pkt_size

    def _build_groups(self):
        """Group packets by GROUP_ID from TOKEN_IDS payload header."""
        for pkt_idx, offset in enumerate(self._packet_offsets):
            typ = self._mm[offset + 3]
            if typ != PayloadType.TOKEN_IDS:
                continue

            length = struct.unpack_from(">H", self._mm, offset + 4)[0]
            if length < 4:  # Need at least GROUP_ID + SEQ_NUM
                continue

            payload_start = offset + HEADER_SIZE
            group_id = struct.unpack_from(">H", self._mm, payload_start)[0]
            seq_num = struct.unpack_from(">H", self._mm, payload_start + 2)[0]

            if group_id not in self._groups:
                self._groups[group_id] = []
            self._groups[group_id].append((seq_num, pkt_idx))

        # Sort packets within each group by sequence number
        for group_id in self._groups:
            self._groups[group_id].sort(key=lambda x: x[0])

        self._group_keys = list(self._groups.keys())

    def _extract_tokens(self, pkt_idx: int) -> Optional[list[int]]:
        """Extract token IDs from a packet by index.

        Returns None if CRC check fails (simulating or real drop).
        """
        offset = self._packet_offsets[pkt_idx]
        length = struct.unpack_from(">H", self._mm, offset + 4)[0]
        pkt_end = offset + HEADER_SIZE + length

        # CRC validation
        crc_stored = struct.unpack_from(">H", self._mm, pkt_end)[0]
        data_slice = bytes(self._mm[offset:pkt_end])
        crc_computed = crc16(data_slice)

        if crc_stored != crc_computed:
            return None  # Real CRC failure

        # Simulated CRC drop
        if self.crc_drop_rate > 0 and random.random() < self.crc_drop_rate:
            return None  # Simulated drop

        # Extract tokens (skip 4-byte GROUP_ID + SEQ_NUM prefix)
        payload_start = offset + HEADER_SIZE + 4
        n_tokens = (length - 4) // 4
        tokens = list(struct.unpack_from(f">{n_tokens}i", self._mm, payload_start))
        return tokens

    def __len__(self) -> int:
        return len(self._group_keys)

    def __getitem__(self, idx: int) -> dict:
        """Return a training example as padded token tensor.

        Returns dict with:
            input_ids:      (max_seq_length,) int64 tensor
            attention_mask: (max_seq_length,) int64 tensor (1=real, 0=pad)
            labels:         (max_seq_length,) int64 tensor (-100=ignored)
        """
        group_id = self._group_keys[idx]
        group = self._groups[group_id]

        # Reassemble tokens from all packets in this group
        all_tokens = []
        dropped_packets = 0
        for _seq_num, pkt_idx in group:
            tokens = self._extract_tokens(pkt_idx)
            if tokens is None:
                dropped_packets += 1
                continue
            all_tokens.extend(tokens)

        # Truncate to max length
        if len(all_tokens) > self.max_seq_length:
            all_tokens = all_tokens[: self.max_seq_length]

        seq_len = len(all_tokens)

        # Pad
        input_ids = all_tokens + [self.pad_token_id] * (self.max_seq_length - seq_len)
        attention_mask = [1] * seq_len + [0] * (self.max_seq_length - seq_len)
        # Labels: same as input_ids for causal LM, -100 for padding
        labels = all_tokens + [-100] * (self.max_seq_length - seq_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    @property
    def stats(self) -> dict:
        """Dataset statistics."""
        return {
            "file": self.filepath,
            "total_packets": len(self._packet_offsets),
            "groups": len(self._group_keys),
            "max_seq_length": self.max_seq_length,
            "crc_drop_rate": self.crc_drop_rate,
            "file_size_mb": self._size / (1024 * 1024),
        }

    def close(self):
        """Release memory mapping."""
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.close()
            self._mm = None
        if hasattr(self, "_fd") and self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __del__(self):
        self.close()


def create_dataloader(
    filepath: str,
    batch_size: int = 8,
    max_seq_length: int = 2048,
    pad_token_id: int = 0,
    crc_drop_rate: float = 0.0,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> tuple[DataLoader, QubGPUDataset]:
    """Create a DataLoader backed by a .qubgpu file.

    Returns (DataLoader, QubGPUDataset) for use in training.
    """
    dataset = QubGPUDataset(
        filepath=filepath,
        max_seq_length=max_seq_length,
        pad_token_id=pad_token_id,
        crc_drop_rate=crc_drop_rate,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    return loader, dataset
