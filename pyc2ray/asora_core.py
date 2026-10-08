# ===================================================================================================
# This module manages the initialization of the ASORA raytracing extension library. It ensures that
# GPU memory has been allocated when GPU-accelerated functions are called.
# ===================================================================================================

import numpy as np

from pyc2ray.load_extensions import libasora

__all__ = [
    "available_memory",
    "check_device_init",
    "density_fraction_to_device",
    "density_fraction_to_host",
    "device_close",
    "device_init",
    "device_trim",
    "flat_contiguous",
    "is_device_init",
    "is_periodic_mode_active",
    "max_q_shells",
    "max_resident_blocks",
    "num_column_density_banks",
    "photo_table_to_device",
    "source_data_to_device",
    "timestep_data_to_device",
]

# This flag indicates whether GPU memory has been correctly allocated before calling any methods.
# NOTE: there is no check if the allocated memory has the correct mesh size when calling a function,
# so the user is responsible for that.


def check_libasora(func):
    def _run_func(*args, **kwargs):
        if libasora is None:
            raise RuntimeError("ASORA Library not loaded")
        return func(*args, **kwargs)

    return _run_func


def check_device_init(func):
    @check_libasora
    def _run_func(*args, **kwargs):
        if not libasora.is_device_init():
            raise RuntimeError(
                "GPU not initialized. Please initialize it by calling device_init"
            )
        return func(*args, **kwargs)

    return _run_func


@check_libasora
def is_device_init() -> bool:
    assert libasora is not None
    return libasora.is_device_init()


@check_libasora
def cells_in_shell(q: int) -> int:
    """Return the number of cells in the given q-shell."""
    assert libasora is not None
    if q < 0:
        raise ValueError("q must be >= 0")
    return libasora.cells_in_shell(q)


@check_libasora
def cells_to_shell(q: int) -> int:
    """Return the number of cells from all shells up to the given q-shell."""
    assert libasora is not None
    if q < 0:
        raise ValueError("q must be >= 0")
    return libasora.cells_to_shell(q)


@check_libasora
def max_q_shells(R: float, N: int) -> int:
    """Return the maximum q-shell number for a given radius and grid size."""
    assert libasora is not None
    if N <= 0:
        raise ValueError("N must be > 0")
    if R < 0:
        raise ValueError("R must be >= 0")
    return libasora.max_q_shells(R, N)


@check_libasora
def is_periodic_mode_active() -> bool:
    """Return whether libasora was compiled with periodic boundary conditions"""
    assert libasora is not None
    return libasora.is_periodic_mode_active()


@check_libasora
def num_column_density_banks() -> int:
    """Return the number of q-shells kept in the libasora column density ring buffer"""
    assert libasora is not None
    return libasora.num_column_density_banks()


@check_libasora
def available_memory() -> int:
    """Return the available device memory in bytes, or 0 if the device is not initialized"""
    assert libasora is not None
    return libasora.available_memory()


@check_device_init
def max_resident_blocks(block_size: int | None = None) -> int:
    """Return the number of raytracing blocks the device can keep resident.

    Each resident block raytraces one source at a time, so this is the maximum number
    of sources raytraced concurrently. Without block_size, the default block size of
    the raytracing kernel is used.
    """
    assert libasora is not None
    if block_size is None:
        return libasora.max_resident_blocks()
    return libasora.max_resident_blocks(block_size)


@check_libasora
def device_init(rank: int) -> None:
    """Initialize GPU and allocate memory for grid data

    Parameters
    ----------
    rank : int
        MPI rank of this process
    """
    assert libasora is not None
    libasora.device_init(rank)


@check_libasora
def device_close() -> None:
    """Deallocate GPU memory"""
    assert libasora is not None
    if libasora.is_device_init():
        libasora.device_close()


@check_device_init
def device_trim() -> None:
    """Return the memory cached by the GPU scratch pool to the device"""
    assert libasora is not None
    libasora.device_trim()


def flat_contiguous(arr: np.ndarray, dtype: type | None = None) -> np.ndarray:
    """Return a flattened, contiguous version of the input array."""
    return np.ascontiguousarray(arr, dtype=dtype).ravel()


@check_device_init
def density_fraction_to_device(ndens: np.ndarray, xh_av: np.ndarray) -> None:
    """Copy the number density and average ionized fraction to the GPU.

    The two are stored interleaved on the device, so that the raytracer reads
    both of a cell's values from one 32-byte sector instead of two. Call once
    per timestep to seed, and again on any rank that receives ``xh_av`` by
    broadcast; in between, the chemistry pass updates the fraction in place on
    the device.

    Parameters
    ----------
    ndens : array of dtype float
        Matter number density of each cell.
    xh_av : array of dtype float
        Average ionized fraction of each cell.
    """
    assert libasora is not None
    cells = np.empty((ndens.size, 2), dtype=np.float64)
    cells[:, 0] = flat_contiguous(ndens)
    cells[:, 1] = flat_contiguous(xh_av)
    libasora.density_fraction_to_device(cells)


@check_device_init
def density_fraction_to_host(ndens: np.ndarray, xh_av: np.ndarray) -> None:
    """Copy the interleaved density/fraction field back from the GPU.

    Both arrays are filled in place. Only the fraction changes on the device;
    the density comes back unchanged.

    Parameters
    ----------
    ndens : array of dtype float
        Filled with the matter number density of each cell.
    xh_av : array of dtype float
        Filled with the average ionized fraction of each cell.
    """
    assert libasora is not None
    cells = np.empty((xh_av.size, 2), dtype=np.float64)
    libasora.density_fraction_to_host(cells)
    # TODO: this copy is unnecessary right now
    ndens.flat[:] = cells[:, 0]
    xh_av.flat[:] = cells[:, 1]


@check_device_init
def source_data_to_device(
    source_pos: np.ndarray,
    source_flux: np.ndarray,
) -> None:
    """Copy the source data to the GPU"""
    assert libasora is not None
    libasora.source_data_to_device(
        flat_contiguous(source_pos), flat_contiguous(source_flux)
    )


@check_device_init
def photo_table_to_device(thin_table: np.ndarray, thick_table: np.ndarray) -> None:
    """Copy radiation tables to GPU (optically thin & thick tables)"""
    assert libasora is not None
    libasora.photo_table_to_device(
        flat_contiguous(thin_table), flat_contiguous(thick_table)
    )


@check_device_init
def timestep_data_to_device(
    xh: np.ndarray, temp: np.ndarray, clump: np.ndarray
) -> None:
    """Copy the fields that stay constant over one timestep to the GPU.

    Call this once per timestep, before the raytracing/chemistry loop. The
    average ionized fraction is seeded on the device from ``xh``, since the two
    are equal at the start of a timestep, and is updated in place by every
    chemistry pass thereafter.

    Parameters
    ----------
    xh : 1D-array of dtype float
        Ionized fraction at the start of the timestep.
    temp : 1D-array of dtype float
        Gas temperature of each cell in K.
    clump : 1D-array of dtype float
        Clumping factor of each cell.
    """
    assert libasora is not None
    libasora.timestep_data_to_device(
        flat_contiguous(xh), flat_contiguous(temp), flat_contiguous(clump)
    )
