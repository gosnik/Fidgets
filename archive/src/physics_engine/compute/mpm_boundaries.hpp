#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Exhaustive, bounded occupied-grid/rigid candidate discovery. The grid keeps
// the default material filter (category 1, all-mask, group zero), matching CPU.
class MpmBoundaryCandidates {
public:
  ~MpmBoundaryCandidates() { shutdown(); }
  MpmBoundaryCandidates() = default;
  MpmBoundaryCandidates(const MpmBoundaryCandidates &) = delete;
  MpmBoundaryCandidates &operator=(const MpmBoundaryCandidates &) = delete;
  bool setup(unsigned grid_nodes, unsigned bodies, unsigned active_nodes = 0);
  void shutdown();
  // Rigid poses: B positions then B quaternions. Shapes: full size.xyz/kind
  // (0 sphere, 1 box, 2 excluded world anchor). Filters: category/mask/group/0.
  // Both input metadata records supply sticky error bits; body metadata.x is
  // count.
  const Storage &build(const Storage &grid_velocity,
                       const Storage &grid_geometry, const Storage &poses,
                       const Storage &shapes, const Storage &filters,
                       const Storage &body_metadata,
                       const Storage &material_metadata);
  // Compacted records: grid node, body index, original candidate index,
  // predicate. Normals indexed by original candidate index: normal.xyz/signed
  // distance.
  const Storage &normals() const { return normals_; }
  const Storage &metadata() const {
    return metadata_;
  } // visits, contacts, error, body count
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  unsigned nodes_ = 0, bodies_ = 0;
  Storage pairs_, normals_, metadata_, active_input_, active_meta_, parameters_;
  Primitives active_compact_;
  unsigned active_capacity_ = 0;
  Primitives compact_;
  std::array<sg_shader, 4> shaders_{};
  std::array<sg_pipeline, 4> pipelines_{};
};
} // namespace fidgets::physics::compute
