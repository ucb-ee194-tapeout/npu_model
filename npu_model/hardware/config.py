import copy
from dataclasses import dataclass, fields, replace

from npu_model.isa import IsaSpec


@dataclass
class ArchStateConfig:
    mrf_depth: int
    """ Read depth of a matrix register (number of rows). """
    mrf_width: int
    """ Read width of a matrix register in bytes. """
    wb_width: int
    """ Read width of a weight buffer entry in bytes. """
    num_x_registers: int
    """ Number of scalar registers. """
    num_csrs: int
    """ Number of control and status registers. """
    num_e_registers: int
    """Number of scaling factor registers."""
    num_m_registers: int
    """ Number of matrix registers. """
    num_wb_registers: int
    """ Number of weight buffer entries. """
    dram_size: int
    """ Bytes of DRAM mapped from ``dram_base``. The EE290 simulation target maps
    64 GiB (``WithExtMemSize(0x10_0000_0000)``); pages are materialized on
    first touch, so the size costs nothing until used. """
    vmem_size: int
    """ Size of vmem in bytes. """
    vmem_line_bytes: int = 32
    """ Width of a VMEM line (``VmemParams.lineBytes``): the unit of every VMEM
    access and of DMA beats. Independent of the tensor register width; the LSU
    converts between register rows and lines. """
    dram_base: int = 0x8000_0000
    """ Physical address of the first DRAM byte (``AtlasMemMap.DRAM_BASE``).
    DMA addresses are the 64-bit ``{dma.base, x[rs]}`` the RTL forms; accesses
    outside ``[dram_base, dram_base + dram_size)`` raise. """
    randomize_init: bool = False
    """ Initialize architectural storage with deterministic pseudo-random data. """
    init_seed: int = 42
    """ Seed used when randomize_init is enabled. """
    numerics: str = "pytorch"
    """ Arithmetic used by Instruction.exec: "pytorch" or "rtl" (bit-exact with the RTL). """


class HardwareConfig:
    """Hardware parameters. Unit sizes and every latency that depends on them
    follow from ``arch_state_config`` (see ``npu_model/geometry.py``); build a
    resized config with ``scaled_config``."""

    name: str
    fetch_width: int
    isa: type[IsaSpec] = IsaSpec
    arch_state_config: ArchStateConfig
    execution_units: dict[str, str]
    offchip_link_width_bits: int = 32
    offchip_link_core_cycles_per_beat: int = 2
    dma_offchip_command_words: int = 2
    vmem_bus_width_bits: int = 512
    vmem_bus_core_cycles_per_beat: int = 1
    vmem_bank_bytes: int = 256 * 1024
    """Contiguous VMEM bank window (six banks in the default RTL)."""

    # DMA engine geometry (atlas/common/DmaParams.scala defaults).
    dma_beat_bytes: int = 32
    """TileLink beat, VMEM line and transfer granularity (DMA_ALIGN)."""
    dma_num_channels: int = 8
    """Channels, and therefore command slots (DMA_CHANNELS)."""
    dma_max_in_flight: int = 64
    """Outstanding TileLink beats; source IDs are 2^ceil(log2(this))."""
    dma_max_transfer_bytes: int = 4096
    """Largest single transfer."""

    # Off-chip memory behind the DMA port (hardware/memory_backend.py).
    dma_memory_backend: str = "curve"
    """Backend kind: "curve" (Mess-style bandwidth-latency curves; params
    ``curves`` names a file in ``npu_model/configs/memory_curves``) or "fixed"
    (rate-limited link with fixed latency, used by directed tests)."""
    dma_memory_params: dict = {"curves": "ee290sim_vcs_probe.json"}
    """Keyword arguments for the backend class. The default curve file was
    measured on VCS simulation of EE290SimConfig, where the DMA port reaches
    DRAMSim2 (DDR3, the Chipyard ``+dramsim`` default) through TileLink
    buffers and a 64-bit AXI memory port: ``scripts/gen_dma_probe_programs.py``
    generates the DMA-side Mess benchmark (a timed 32 B probe against
    background traffic at a sweep of sizes and load/store mixes),
    ``scripts/fit_dma_probe_curve.py`` turns the VCS logs into the file. The
    file gives a lead-off latency of about 46 cycles per Get and 42 per Put
    and a streaming rate of about 23 cycles per 32-byte beat. Measured with
    DRAMSim2 refresh disabled (the default ini with ``REFRESH_PERIOD=100000000``),
    because refresh adds up to about 130 cycles per transfer window depending
    on when the program starts, which no memory model can reproduce.
    Nothing is fitted; ``scripts/calibrate_dma_backend.py`` reports the
    residual against ``calibration/dma/programs/perf_dma_*.S`` using the
    measurements in ``calibration/dma/measurements/ee290sim_vcs.json``."""
    dma_memory_latency_cycles: int | None = None
    """"fixed": channel A fire to channel D valid. None derives the spec's command-overhead cycles."""
    dma_memory_cycles_per_beat: int | None = None
    """"fixed": minimum cycles between accepted beats. None derives the spec's serialized-link rate."""

    clock_period_seconds: float = 1.0
    energy_op_models: dict = {}
    energy_background_power_w: dict = {}
    """Unit (``npu_model.energy.UNITS``) -> watts drawn every cycle; see ``EnergyParameters``."""


def scaled_arch_state(arch: ArchStateConfig, tile: int) -> ArchStateConfig:
    """``arch`` with T x T tensor registers and T x T FP8 weight slots."""
    return replace(arch, mrf_depth=tile, mrf_width=tile, wb_width=tile * tile)


def apply_overrides(config: HardwareConfig, overrides: dict[str, object]) -> HardwareConfig:
    """Set ``overrides`` on ``config`` in place: ``ArchStateConfig`` fields go to
    ``config.arch_state_config``, anything else must already be a config attribute."""
    arch_fields = {f.name for f in fields(ArchStateConfig)}
    arch = {name: value for name, value in overrides.items() if name in arch_fields}
    for name, value in overrides.items():
        if name in arch:
            continue
        if not hasattr(config, name):
            raise AttributeError(f"{type(config).__name__} has no parameter {name!r}")
        setattr(config, name, value)
    if arch:
        config.arch_state_config = replace(config.arch_state_config, **arch)
    return config


def scaled_config(base: type[HardwareConfig] | HardwareConfig, tile: int, **overrides) -> HardwareConfig:
    """A copy of ``base`` resized to tile N, as the RTL's ``AtlasParams.withTileDim``:
    N x N tensor registers, N x N MXU arrays and weight slots, N / 2 BF16 lanes.
    VMEM (its line width included) and the DMA are unchanged. ``overrides``
    (e.g. ``vmem_size``) are applied last; the result is validated."""
    from npu_model.geometry import validate

    config = base() if isinstance(base, type) else copy.copy(base)
    # Never mutate the class-level objects other instances share.
    for name in ("execution_units", "dma_memory_params", "energy_op_models", "energy_background_power_w"):
        setattr(config, name, dict(getattr(config, name)))
    config.arch_state_config = scaled_arch_state(config.arch_state_config, tile)
    apply_overrides(config, overrides)
    validate(config)
    return config
