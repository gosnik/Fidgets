#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Six consistent tetrahedra per grid cell, followed by stable triangle
// compaction. Two records per vertex: position/1 and outward unit normal/0.
class MpmSurfaceMesh {
public:
  MpmSurfaceMesh() = default;
  ~MpmSurfaceMesh() { shutdown(); }
  MpmSurfaceMesh(const MpmSurfaceMesh &) = delete;
  MpmSurfaceMesh &operator=(const MpmSurfaceMesh &) = delete;
  bool setup(std::array<unsigned, 3> dimensions, float isovalue);
  void shutdown();
  void build(const Storage &field, const Storage &field_metadata,
             const Storage &geometry);
  const Storage &vertices() const { return vertices_; }
  const Storage &metadata() const { return metadata_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  unsigned nodes_ = 0, triangles_ = 0;
  Storage settings_, metadata_, triangles_data_, flags_, vertices_;
  Primitives compaction_;
  std::array<sg_shader, 4> shaders_{};
  std::array<sg_pipeline, 4> pipelines_{};
};
} // namespace fidgets::physics::compute
