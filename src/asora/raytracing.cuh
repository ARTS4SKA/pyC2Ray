#pragma once

#include "rates.cuh"
#include "shortchar.cuh"

#include "resident_tag.h"
#include "utils.cuh"

#include <cuda_runtime.h>
#include <cuda/std/array>

namespace asora {
    namespace resident_tag {

        struct photo_ion_thin : base<double> {};   ///< Optically thin photoion. table
        struct photo_ion_thick : base<double> {};  ///< Optically thick photoion. table
        struct source_flux : base<double> {};      ///< Source flux array
        struct source_position : base<int> {};     ///< Source position array

    }  // namespace resident_tag

    /// Threads per block of the raytracing kernel when the caller does not set it.
    constexpr size_t default_block_size = 256;

    /* @brief Number of raytracing blocks the device can keep resident
     *
     * Each resident block raytraces one source at a time, so this is the maximum
     * number of sources raytraced concurrently.
     *
     * @param block_size Threads per block, as passed to do_all_sources_gpu
     * @return Resident blocks over the whole device, never zero
     * @throw std::runtime_error if the device is not initialized, or if no block of
     * block_size threads fits on a multiprocessor
     */
    size_t max_resident_blocks(size_t block_size = default_block_size);

    /* @brief Raytrace all sources and compute photoionization rates
     *
     * Performs GPU-accelerated raytracing for all radiation sources to calculate
     * photoionization rates across the simulated volume.
     *
     * @param R Maximum propagation radius for photons from the source
     * @param sig Ionization cross section
     * @param dr Co-moving dimension of one grid cell
     * @param phi_ion Output array for computed photoionization rates
     * @param num_src Number of radiation sources
     * @param m1 Grid dimension size for a cubic domain (total grid points = m1^3)
     * @param minlogtau Minimum log10(optical depth)
     * @param dlogtau Step size in log10(optical depth)
     * @param num_tau Number of optical depth bins
     * @param block_size GPU block size for kernel launch (default: default_block_size)
     *
     * @note The number of blocks is not a parameter: it is resolved from the
     * device occupancy of the kernel, the memory the per-block column density
     * buffers need, and the number of sources. Every block then takes the next
     * source from a shared counter, so a block that finishes early picks up the
     * next source instead of waiting for the rest of the grid.
     */
    void do_all_sources_gpu(
        double R, double sig, double dr, double *phi_ion, size_t num_src, size_t m1,
        double minlogtau, double dlogtau, size_t num_tau,
        size_t block_size = default_block_size
    );

    /* @brief Data structure for chemical element properties used in raytracing
     */
    struct element_data {
        /// Output array for photoionization rates
        double *__restrict__ photo_ionization;

        /// Column density along rays
        double *__restrict__ column_density;

        /// Photoionization cross section
        double cross_section;
    };

    /* @brief Read-only map of number and fractional densities
     *
     * The two fields are stored interleaved, one pair per cell, because the
     * raytracer reads both at the same scattered cell index. Pairing them means a
     * cell costs one 32-byte sector instead of two.
     */
    struct density_maps {
        /// Interleaved {number density, ionized hydrogen fraction} per cell
        const double2 *__restrict__ cells;

        /// Get hydrogen density value at the specified index
        __device__ double get(size_t index) const;
    };

    /* @brief GPU kernel for raytracing and photoionization evolution
     *
     * CUDA kernel that performs the core raytracing computation, propagating rays
     * from all sources through the computational domain and computing photoionization
     * rates based on optical depth and cross sections.
     *
     * The grid is persistent: each block owns one column density buffer for the
     * whole launch, starts from the source with its own index and then takes the
     * next source from a shared counter when it is done with the current one. The
     * grid is sized to the device rather than to the source count, and the work is
     * balanced dynamically between blocks.
     *
     * @param lut Lookup table for short char interpolation
     * @param m1 Grid dimension size
     * @param dr Co-moving dimension of a grid pixel
     * @param R_max Maximum propagation radius for photons from the source
     * @param num_src Number of sources to process
     * @param src_pos Array of source positions (integer grid coordinates)
     * @param src_flux Array of source luminosities/flux values
     * @param data_HI Element data structure for neutral hydrogen
     * @param densities Density maps containing ndens and ionization fractions
     * @param ion_tables Lookup tables for photoionization cross sections
     * @param logtau Logarithmically-spaced optical depth grid
     */
    __global__ void evolve0D_gpu(
        shortchar_lut lut, size_t m1, double dr, double R_max, size_t num_src,
        const int *src_pos, const double *src_flux, element_data data_HI,
        density_maps densities, photo_tables<double> ion_tables, linspace<double> logtau
    );

}  // namespace asora
