#pragma once
#include "elastic_solve.hpp"

namespace fidgets::physics::compute {
struct DeviceSurfaceContact {
    unsigned body = 0;
    std::array<unsigned, 3> nodes{};
};
struct DynamicSurfaceSlots {
    // {body, node A, B, C}, one record per capacity slot.
    const Storage &definitions;
    // {body count, active slot count, sticky errors, node count}.
    const Storage &metadata;
};
struct SurfaceCouplingInput {
    const Storage &rigid_poses, &rigid_properties, &elastic_positions;
    // {dt, maximum residual (0 disables rejection), 0, 0}, FP32.
    const Storage &settings;
    const Storage &rigid_metadata, &elastic_metadata;
    // Three records per body/triangle slot:
    // FP32 {weights.xyz, friction}, {normal.xyz, analytic sphere radius (0 for a material point)},
    // {local material point.xyz, UINT active (0/1)}. Normal points toward the rigid body.
    const Storage &patches;
    const DynamicSurfaceSlots *dynamic_slots = nullptr;
};
// Two-way unilateral interface for supplied surface patches. Geometry generation
// and persistent feature matching belong to the owner. begin snapshots patch
// payloads and initial material points; subsequent methods consume only GPU state.
class SurfaceCoupling {
  public:
    static constexpr unsigned max_surfaces = 65536;
    ~SurfaceCoupling() { shutdown(); }
    SurfaceCoupling() = default;
    SurfaceCoupling(const SurfaceCoupling &) = delete;
    SurfaceCoupling &operator=(const SurfaceCoupling &) = delete;
    bool setup(unsigned bodies, unsigned nodes, const std::vector<DeviceSurfaceContact> &);
    bool setup_dynamic(unsigned bodies, unsigned nodes, unsigned capacity, unsigned max_body_contacts = 4096);
    void shutdown();
    // Supply initial authoritative poses/nodes here and trial iterates thereafter.
    void begin(const SurfaceCouplingInput &);
    void assemble(const SurfaceCouplingInput &);
    void targets(const SurfaceCouplingInput &);
    void dual(const SurfaceCouplingInput &);
    void finish(const SurfaceCouplingInput &);
    void commit(const SurfaceCouplingInput &);
    const Storage &force_blocks() const { return forces_; }
    const Storage &target_values() const { return targets_; }
    const Storage &history() const { return history_; }
    const Storage &working_state() const { return state_; }
    const Storage &diagnostics() const { return diagnostics_; }
    unsigned slot_capacity() const { return count_; }
    const Storage &dynamic_topology() const { return dynamic_topology_; }
    const Storage &dynamic_metadata() const { return dynamic_metadata_; }
    // {input slots, maximum body valence, errors, capacity}.
    const Storage &slot_diagnostics() const { return slot_diagnostics_; }
    const Storage &body_adjacency() const { return adjacency_; }
    const std::vector<std::array<unsigned, 3>> &surface_nodes() const { return surface_nodes_; }
    std::uint64_t resident_bytes() const;

  private:
    bool setup_impl(unsigned, unsigned, const std::vector<DeviceSurfaceContact> &, unsigned, unsigned);
    void validate(const SurfaceCouplingInput &, bool prepared) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    void gate(const SurfaceCouplingInput &, bool finish = false);
    unsigned bodies_ = 0, nodes_ = 0, count_ = 0, outer_updates_ = 0;
    bool prepared_ = false, targets_ready_ = false, finished_ = false;
    std::array<std::uint32_t, 7> inputs_{};
    std::vector<std::array<unsigned, 3>> surface_nodes_;
    Storage definitions_, adjacency_, state_, targets_, forces_, history_, diagnostics_, control_,
        parameters_;
    bool dynamic_ = false;
    Primitives slot_sorter_;
    Storage slot_keys_, slot_sort_meta_, slot_control_, slot_diagnostics_, patch_snapshot_, dynamic_topology_,
        dynamic_metadata_;
    std::array<sg_shader, 13> shaders_{};
    std::array<sg_pipeline, 13> pipelines_{};
};
} // namespace fidgets::physics::compute
