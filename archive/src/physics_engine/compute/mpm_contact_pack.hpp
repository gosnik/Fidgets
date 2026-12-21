#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
class MpmContactPack {
public:
  MpmContactPack() = default;
  ~MpmContactPack() { shutdown(); }
  MpmContactPack(const MpmContactPack &) = delete;
  MpmContactPack &operator=(const MpmContactPack &) = delete;
  bool setup(unsigned contacts);
  void shutdown();
  // Discovery metadata uses count in y. Rigid state uses 2B poses, 3B
  // velocities (integer motion mode in first B w), B mass/inertia records,
  // and at least B material records (friction in x).
  void pack(const Storage &pairs, const Storage &normals,
            const Storage &discovery_metadata, const Storage &nodes,
            const Storage &geometry, const Storage &poses,
            const Storage &velocities, const Storage &properties,
            const Storage &materials);
  const Storage &contacts() const { return contacts_; }
  const Storage &metadata() const { return metadata_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  unsigned capacity_ = 0;
  Storage contacts_, metadata_;
  std::array<sg_shader, 3> shaders_{};
  std::array<sg_pipeline, 3> pipelines_{};
};
} // namespace fidgets::physics::compute
