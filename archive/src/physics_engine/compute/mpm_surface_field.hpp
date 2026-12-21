#pragma once
#include "maths.h"
#include "primitives.hpp"
namespace fidgets::physics::compute {
struct MpmSurfaceGrid {
  avbd::float3 origin{};
  std::array<unsigned, 3> size{17, 17, 17};
  float spacing = .1f, support = .2f;
};
// Render-only compact-kernel volume field from accepted nine-record particles.
// Output is (density, gradient.xyz); outward normals follow -gradient.
class MpmSurfaceField {
public:
  MpmSurfaceField() = default;
  ~MpmSurfaceField() { shutdown(); }
  MpmSurfaceField(const MpmSurfaceField &) = delete;
  MpmSurfaceField &operator=(const MpmSurfaceField &) = delete;
  bool setup(unsigned particles, MpmSurfaceGrid);
  void shutdown();
  void build(const Storage &particles, const Storage &material_metadata);
  const Storage &field() const { return field_; }
  const Storage &metadata() const { return metadata_; }
  const Storage &geometry() const { return geometry_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  unsigned particles_ = 0;
  Storage field_, metadata_, geometry_;
  std::array<sg_shader, 3> shaders_{};
  std::array<sg_pipeline, 3> pipelines_{};
};
} // namespace fidgets::physics::compute
