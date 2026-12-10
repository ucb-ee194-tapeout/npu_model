from enum import IntEnum


class Location(IntEnum):
    Fetch = 0
    S1 = 1
    Scalar0 = 2
    Matrix0 = 3
    Matrix1 = 4
    Vector0 = 5
    XLU = 6
    DMA0 = 7
    LSU = 8


class AbortCause(IntEnum):
    RuntimeError = 0
    Halt = 1


class StallCause(IntEnum):
    Delay = 0
    DmaWait = 1


class RegisterFile(IntEnum):
    pc = 0
    xrf = 1
    erf = 2
    csrf = 3
