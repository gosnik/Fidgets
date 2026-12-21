#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Transient boundary views of authoritative DEM state, not rigid body proxies.
class MpmGrainBridge {
public:
  ~MpmGrainBridge() { shutdown(); }
  bool setup(unsigned grains);
  void shutdown();
  void pack(const Storage &spheres, const Storage &motion,
            const Storage &rotation, const Storage &grain_materials,
            const Storage &identities, const Storage &geometry,
            const Storage &grain_metadata);
  void prepare_scatter(const Storage &solved_velocity, const Storage &motion,
                       const Storage &identities, const Storage &world_gate);
  void commit(const Storage &motion, const Storage &world_gate);
  const Storage &poses() const { return poses_; }
  const Storage &shapes() const { return shapes_; }
  const Storage &properties() const { return properties_; }
  const Storage &materials() const { return materials_; }
  const Storage &velocities() const { return velocities_; }
  const Storage &metadata() const { return metadata_; }
  std::uint64_t resident_bytes() const;

private:
  void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
  unsigned count_ = 0, motion_id_ = 0, identity_id_ = 0, gate_id_ = 0;
  bool prepared_ = false;
  Storage poses_, shapes_, properties_, materials_, velocities_, identities_,
      metadata_, trial_;
  std::array<sg_shader, 5> shaders_{};
  std::array<sg_pipeline, 5> pipelines_{};
};
} // namespace fidgets::physics::compute
