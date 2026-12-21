#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
struct ScheduleConfig {
    std::uint32_t vertex_capacity = 0, edge_capacity = 0;
    std::uint32_t max_colors = 64, max_rounds = 64;
    bool cache_topology = false;
};
struct ScheduleResult {
    // Per vertex: color (UINT_MAX if not writable), writable flag, assignment round, local error.
    const Storage &colors;
    // Sorted directed arcs: vertex, neighbor, original edge index, endpoint side.
    const Storage &adjacency;
    // Separate capacity-sized blocks of start/end records; range bounds in x.
    const Storage &ranges;
};
// Device graph construction and deterministic parallel greedy coloring. A color
// contains no edge between writable vertices. Budgets fail the entire schedule.
class ConstraintSchedule {
  public:
    static constexpr std::uint32_t max_vertices = 1u << 17, max_edges = 1u << 19;
    ~ConstraintSchedule() { shutdown(); }
    ConstraintSchedule() = default;
    ConstraintSchedule(const ConstraintSchedule &) = delete;
    ConstraintSchedule &operator=(const ConstraintSchedule &) = delete;
    bool setup(ScheduleConfig, const char *label_prefix = "physics-state-schedule");
    void shutdown();
    // Exact allocations: vertices[vertex_capacity].x is 0/1 writable; other lanes opaque.
    // edges[edge_capacity].xy are distinct vertex indices (either order, duplicates allowed).
    // metadata {active vertices, active edges on entry/color count on exit, sticky errors, preserved}.
    // No allocation, upload, readback, waiting or frame commit during build.
    ScheduleResult build(const Storage &vertices, const Storage &edges, const Storage &metadata);
    // Build domain-local adjacency for use with a separately colored union graph.
    // Returned colors are unassigned; metadata.y is zero, diagnostics.x retains
    // the active edge count. Validation errors still propagate through metadata.
    ScheduleResult build_adjacency(const Storage &vertices, const Storage &edges, const Storage &metadata);
    const Storage &diagnostics() const { return diagnostics_; }
    const Storage &cache_diagnostics() const { return cache_probe_; }
    ScheduleConfig config() const { return config_; }
    std::uint64_t resident_bytes() const;

  private:
    ScheduleResult build_impl(const Storage &, const Storage &, const Storage &, bool color);
    void dispatch(unsigned, std::initializer_list<sg_view>, int, std::uint32_t);
    bool owns(sg_buffer) const;
    ScheduleConfig config_{};
    bool island_cache_ = false;
    Primitives sorter_;
    sg_buffer sorted_buffer_{};
    Storage arcs_, ranges_, colors_[2], summary_, control_, sort_meta_, diagnostics_, parameters_;
    Storage cached_vertices_, cached_edges_, cached_adjacency_, cache_state_, cache_probe_;
    std::vector<Storage> reductions_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 17> shaders_{};
    std::array<sg_pipeline, 17> pipelines_{};
};
} // namespace fidgets::physics::compute
