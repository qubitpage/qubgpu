"""QubGPU Neural Datagram Protocol — Python Reference Implementation."""

from .qubgpu import (
    PREAMBLE,
    Source,
    Destination,
    PayloadType,
    KnowledgePacket,
    QubGPUFile,
    crc16,
)

__version__ = "1.0.0"
__all__ = [
    "PREAMBLE",
    "Source",
    "Destination",
    "PayloadType",
    "KnowledgePacket",
    "QubGPUFile",
    "crc16",
]
