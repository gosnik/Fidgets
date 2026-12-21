#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
struct IncidenceScheduleConfig {
    std::uint32_t node_capacity = 0, constraint_capacity = 0;
    std::uint32_t max_colors = 64, max_rounds = 64, max_visits = 4096;
};
struct IncidenceScheduleResult {
    // One record per constraint: color (UINT_MAX if no writable nodes),
    // writable flag, assignment round, local error. Only valid with metadata.z == 0.
    const Storage &colors;
    // Sorted {node, constraint, local node slot, 0}. Unused entries sort last.
    const Storage &incidence;
    // Separate node_capacity-sized blocks of start/end records; bounds in x.
    const Storage &ranges;
};
// Colors dynamic constraints by their shared writable nodes without materializing
// a quadratic graph of pairwise conflicts. Topology may change on device between
// builds. All buffers are retained; no CPU observation enters build().
class IncidenceSchedule {
  public:
    static constexpr std::uint32_t max_nodes = 1u << 17, max_constraints = 1u << 18;
    ~IncidenceSchedule() { shutdown(); }
    IncidenceSchedule() = default;
    IncidenceSchedule(const IncidenceSchedule &) = delete;
    IncidenceSchedule &operator=(const IncidenceSchedule &) = delete;
    bool setup(IncidenceScheduleConfig, const char *label_prefix = "physics-state-incidence");
    void shutdown();
    // Exact capacities. nodes[i].x is 0/1 writable, other words opaque.
    // topology[i] contains up to four distinct node indices; UINT_MAX marks
    // unused slots. All-unused constraints and fixed-only constraints need no color.
    // metadata {active nodes, constraints on entry / colors on exit, errors, opaque}.
    // max_visits bounds the sum of writable incidence-list lengths per constraint,
    // including itself. Color, round and traversal exhaustion reject the entire build.
    IncidenceScheduleResult build(const Storage &nodes, const Storage &topology, const Storage &metadata);
    // {input constraint count, writable constraint count, assignment rounds, errors}.
    const Storage &diagnostics() const { return diagnostics_; }
    IncidenceScheduleConfig config() const { return config_; }
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, int, std::uint32_t);
    bool owns(sg_buffer) const;
    IncidenceScheduleConfig config_{};
    Primitives sorter_;
    sg_buffer sorted_buffer_{};
    Storage incidence_, ranges_, colors_[2], summary_, control_, sort_meta_, diagnostics_, parameters_;
    std::vector<Storage> reductions_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 7> shaders_{};
    std::array<sg_pipeline, 7> pipelines_{};
};
} // namespace fidgets::physics::compute
