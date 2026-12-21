#include "mpm_packing.hpp"
#include <cstring>
#include <stdexcept>

namespace fidgets::physics::compute {
namespace {
Record encode(float x, float y, float z, float w) {
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    const float values[4]{x, y, z, w};
    Record result;
    std::memcpy(&result, values, sizeof(result));
    return result;
}
Record encode(avbd::float3 xyz, float w) { return encode(xyz.x, xyz.y, xyz.z, w); }
std::array<float, 4> decode(Record record) {
    std::array<float, 4> result;
    std::memcpy(result.data(), &record, sizeof(record));
    return result;
}
avbd::float3 xyz(const std::array<float, 4> &v) { return {v[0], v[1], v[2]}; }
} // namespace
PackedMpm pack_mpm(MpmGridDescription grid, const std::vector<MpmPoint> &points) {
    // Share the CPU domain's capacity, stencil, material and SPD validation.
    const MpmDomain validated(grid, points);
    PackedMpm packed;
    packed.grid = {encode(grid.origin, grid.spacing),
                   Record{grid.size[0], grid.size[1], grid.size[2], unsigned(points.size())}};
    packed.points.reserve(points.size() * mpm_point_records);
    for (const auto &p : validated.points()) {
        packed.points.push_back(encode(p.position, p.mass));
        packed.points.push_back(encode(p.velocity, p.rest_volume));
        for (unsigned row = 0; row < 3; ++row)
            packed.points.push_back(encode(p.affine[row], 0));
        for (unsigned row = 0; row < 3; ++row)
            packed.points.push_back(encode(p.strain[row], 0));
        packed.points.push_back(encode(p.volume_ratio, p.material.shear_modulus,
                                       p.material.lame_lambda, p.material.relaxation_rate));
    }
    return packed;
}
UnpackedMpm unpack_mpm(const PackedMpm &packed) {
    const auto geometry = decode(packed.grid[0]);
    const auto dimensions = packed.grid[1];
    if (dimensions.w > 65536 ||
        packed.points.size() != std::size_t(dimensions.w) * mpm_point_records)
        throw std::invalid_argument("Invalid packed MPM particle capacity");
    UnpackedMpm result;
    result.grid = {xyz(geometry), {dimensions.x, dimensions.y, dimensions.z}, geometry[3]};
    result.points.reserve(dimensions.w);
    for (unsigned i = 0; i < dimensions.w; ++i) {
        const auto *records = packed.points.data() + i * mpm_point_records;
        const auto position = decode(records[0]), velocity = decode(records[1]), material = decode(records[8]);
        MpmPoint p;
        p.position = xyz(position); p.mass = position[3];
        p.velocity = xyz(velocity); p.rest_volume = velocity[3];
        for (unsigned row = 0; row < 3; ++row) {
            if (records[2 + row].w != 0 || records[5 + row].w != 0)
                throw std::invalid_argument("Nonzero packed MPM matrix padding");
            p.affine[row] = xyz(decode(records[2 + row]));
            p.strain[row] = xyz(decode(records[5 + row]));
        }
        p.volume_ratio = material[0];
        p.material = {material[1], material[2], material[3]};
        result.points.push_back(p);
    }
    const MpmDomain validated(result.grid, result.points);
    return result;
}
} // namespace fidgets::physics::compute
