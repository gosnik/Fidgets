#pragma once
#include "record.hpp"
#include "../solvers/mpm.hpp"

namespace fidgets::physics::compute {
// Nine interleaved records per particle, all FP32 bit patterns:
// 0 position.xyz/mass; 1 velocity.xyz/rest volume;
// 2..4 APIC affine matrix rows/zero; 5..7 strain matrix rows/zero;
// 8 volume ratio/shear modulus/Lame lambda/relaxation rate.
// Grid: origin.xyz/spacing followed by unsigned nx,ny,nz,particle count.
// Packing/unpacking are setup and diagnostic boundaries, never simulation passes.
constexpr unsigned mpm_point_records = 9;
struct PackedMpm {
    std::array<Record, 2> grid{};
    std::vector<Record> points;
};
PackedMpm pack_mpm(MpmGridDescription, const std::vector<MpmPoint> &);
struct UnpackedMpm {
    MpmGridDescription grid;
    std::vector<MpmPoint> points;
};
UnpackedMpm unpack_mpm(const PackedMpm &);
} // namespace fidgets::physics::compute
