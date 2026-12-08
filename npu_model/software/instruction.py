from eventtrace_py import Events, Extra, Field, Identity, Lifecycle, TracedObject, U32, U64, event, object_type
from ..logging.types import AbortCause, Location, StallCause

from ..isa import Instruction
from ..isa_types import ScalarReg, ScalarRegL, ExponentReg, ExponentRegL, MatrixReg, MatrixRegL, Accumulator, AccumulatorL, WeightBuffer, WeightBufferL


# Utility Functions to be used for writing programs:
def x(val: ScalarRegL) -> ScalarReg:
    """
    Casts an integer as a Scalar Register

    Args:
        val: an integer from 0–31 to cast
    
    Returns:
        A reference to the corresponding scalar register
    
    Raises:
        ValueError: if val is not 0–31.
    """
    return ScalarReg(val)

def e(val: ExponentRegL) -> ExponentReg:
    """
    Casts an integer as a Exponent Register

    Args:
        val: an integer from 0–31 to cast
    
    Returns:
        A reference to the corresponding exponent register
    
    Raises:
        ValueError: if val is not 0–31.
    """
    return ExponentReg(val)

def m(val: MatrixRegL) -> MatrixReg:
    """
    Casts an integer as a Matrix Register

    Args:
        val: an integer from 0–63 to cast
    
    Returns:
        A reference to the corresponding exponent register
    
    Raises:
        ValueError: if val is not 0–63.
    """
    return MatrixReg(val)

def w(val: WeightBufferL) -> WeightBuffer:
    """
    Casts an integer as a Matrix Register

    Args:
        val: an integer from 0–63 to cast
    
    Returns:
        A reference to the corresponding exponent register
    
    Raises:
        ValueError: if val is not 0–63.
    """
    return WeightBuffer(val)

def acc(val: AccumulatorL) -> Accumulator:
    """
    Casts an integer as a Matrix Register

    Args:
        val: an integer from 0–63 to cast
    
    Returns:
        A reference to the corresponding exponent register
    
    Raises:
        ValueError: if val is not 0–63.
    """
    return Accumulator(val)

@object_type(name="instruction")
class Uop(TracedObject):
    """
    A dynamic instruction instance that is executing in the simulation
    """

    id: Identity[U64]
    pc: Field[U32]
    location: Extra[Location]
    _next_id: int = 0

    @property
    def bits(self) -> Field[U32]:
        return self.insn.to_bytecode()

    class et(Events):
        """The instruction's EventTrace events, recorded as uop.et.<event>(cycle, ...)."""

        # Fetch finishes at this edge; the instruction occupies S1 next cycle.
        @event(lifecycle=Lifecycle.CREATE, location=Location.S1)
        def fetch(self, cycle: int, pc: U32, bits: U32): ...

        # Observe current S1 processing without assigning another future transition.
        @event
        def enter_s1(self, cycle: int): ...

        @event
        def issue(self, cycle: int, location: Location, unit: Location): ...

        @event
        def retire(self, cycle: int): ...

        @event(blocks=True)
        def blocked(self, cycle: int, cause: StallCause): ...

        @event(lifecycle=Lifecycle.COMPLETE)
        def complete(self, cycle: int): ...

        @event(lifecycle=Lifecycle.ABORT)
        def abort(self, cycle: int, cause: AbortCause): ...

    def __init__(self, insn: Instruction, pc: int = 0, *, trace=None) -> None:
        self.bind_trace(trace, scope="npu.core")
        self.id = Uop._next_id
        Uop._next_id += 1
        self.insn = insn
        # IMEM word index captured at fetch; never reconstruct it from the
        # current fetch PC (which can redirect or remain stalled).
        self.pc = pc

        self.execute_delay: int = 0
        """the number of execute stalling cycles left"""
