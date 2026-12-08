"""Recording session. Events are written by the model's decorated methods.

The Logger/LoggerConfig names are retained for existing simulation callers;
this module no longer builds Chrome Trace JSON or tracks instruction lifetimes.
"""

import os
from dataclasses import dataclass
from enum import Enum

from eventtrace_py import U16, U64, Counter, Events, TraceSource, Writer, event

from ..software.instruction import Uop
from .types import RegisterFile


class LaneType(Enum):
    IFU = 0
    EXU_BASE = 1


class RetireType(Enum):
    RETIRE = 0
    FLUSH = 1


@dataclass
class LoggerConfig:
    filename: str | None = "trace.eventtrace"


# The model's name, for its manifest, atlas.eventtrace.json, which the writer puts
# beside each trace, so that the trace's folder is the recording's bundle.
DESIGN = "atlas"
MANIFEST = f"{DESIGN}.eventtrace.json"


class RegisterTrace(TraceSource):
    class et(Events):
        @event
        def write(
            self, cycle: int, regfile: RegisterFile, index: U16, value: Counter[U64]
        ): ...


class Logger:
    writer = None
    registers = None

    def __init__(self, config: LoggerConfig, process_name="NPU", lane_names=None):
        self.config = config
        self.writer = None
        self.manifest_path = None
        self.registers = RegisterTrace().bind_trace(None, scope="npu.core")
        if config.filename is None or config.filename == os.devnull:
            return
        self.writer = Writer(
            config.filename,
            design=DESIGN,
            sources=[(Uop, "npu.core"), (RegisterTrace, "npu.core")],
        )
        self.registers = RegisterTrace().bind_trace(self.writer, scope="npu.core")
        self.manifest_path = self.writer.manifest_path

    def close(self):
        if self.writer is not None:
            self.writer.close()
