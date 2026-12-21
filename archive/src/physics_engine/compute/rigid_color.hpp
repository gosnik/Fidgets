#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Small rigid worlds solve all colors in one workgroup, retaining poses in
// workgroup memory between colors. Each color has a common error gate before
// pose writes. Histories use the ordinary dual/commit paths; large worlds fall
// back. Independent active islands and disjoint contact ranges in full-domain
// worlds can use separate workgroups (two bodies per lane).
class RigidColor {
  public:
    ~RigidColor() { shutdown(); }
    static bool supports(unsigned bodies, unsigned joints, unsigned contacts, unsigned colors);
    bool setup(unsigned bodies, unsigned joints, unsigned contacts, unsigned colors, bool parallel_islands = false,
               bool partition_contacts = false, bool pointer_tiles = false,
               unsigned iterations_per_dispatch = 1, bool resident_iterations = false,
               bool spread_contacts = false);
    bool uses_contact_tiles(const Storage *active) const { return partition_contacts_ && !active; }
    void shutdown();
    bool ready() const { return packed_.count() != 0; }
    void iterate(const Storage &joint_state, const Storage &contact_state, const Storage &joint_graph,
                 const Storage &contact_graph, const Storage &joint_adjacency,
                 const Storage &contact_adjacency, const Storage &poses, const Storage &target,
                 const Storage &properties, const Storage &step, const Storage &metadata,
                 const Storage &forces, const Storage &selected, const Storage *active = nullptr, bool indirect = true,
                 bool reuse_pack = false, bool defer_publish = false, unsigned workgroup_iterations = 1);
    // Whole-interval single-workgroup solve for full-domain, contact-only worlds
    // of at most 256 bodies with one (empty) joint slot. Native GL only.
    bool resident() const { return pipelines_[11].id != 0; }
    // The resident pipeline evaluates one contact arc per lane and sums each body's
    // arcs afterwards. Results agree with the canonical order within rounding.
    bool spread_contacts() const { return spread_contacts_; }
    // Pack, then run every iteration's color sweep and contact dual in one
    // dispatch. Metadata and both constraint states end exactly as after the
    // equivalent per-iteration dispatch sequence.
    void iterate_resident(const Storage &joint_state, const Storage &contact_state, const Storage &joint_graph,
                          const Storage &contact_graph, const Storage &joint_adjacency,
                          const Storage &contact_adjacency, const Storage &poses, const Storage &target,
                          const Storage &properties, const Storage &step, const Storage &metadata,
                          const Storage &forces, const Storage &selected, const Storage &joint_errors,
                          const Storage &contact_errors, unsigned iterations);
    const Storage &packed_state() const { return packed_; }
    const Storage &island_errors() const { return island_errors_; }
    std::uint64_t resident_bytes() const { return 16ull * (packed_.count() + identity_.count() + island_errors_.count()); }

  private:
    unsigned min_contact_range() const;
    Storage packed_, identity_, island_errors_;
    bool parallel_islands_ = false, partition_contacts_ = false, pointer_tiles_ = false, spread_contacts_ = false;
    unsigned iterations_per_dispatch_ = 1;
    std::array<sg_shader, 12> shaders_{};
    std::array<sg_pipeline, 12> pipelines_{};
};
} // namespace fidgets::physics::compute
