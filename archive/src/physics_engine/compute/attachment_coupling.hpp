#pragma once
#include "elastic_solve.hpp"

namespace fidgets::physics::compute {
struct DeviceAttachment {
    unsigned body = 0, node = 0;
    avbd::float3 local{};
};
struct AttachmentInput {
    const Storage &rigid_poses, &rigid_properties, &elastic_positions;
    // {dt, maximum interface residual (0 disables rejection), 0, 0} FP32.
    const Storage &settings;
    const Storage &rigid_metadata, &elastic_metadata;
};
// Static attachment interface. Raw slots belong to the owner; lifecycle/handle
// validation happens before setup. All physical values and iteration state are GPU-owned.
class AttachmentCoupling {
  public:
    static constexpr unsigned max_attachments = 65536;
    ~AttachmentCoupling() { shutdown(); }
    AttachmentCoupling() = default;
    AttachmentCoupling(const AttachmentCoupling &) = delete;
    AttachmentCoupling &operator=(const AttachmentCoupling &) = delete;
    bool setup(unsigned bodies, unsigned nodes, const std::vector<DeviceAttachment> &);
    void shutdown();
    // Reset scaled interface duals once per timestep; calibrate rho from masses/dt.
    void begin(const AttachmentInput &);
    // Rigid proximal solve: assemble at each current rigid pose with elastic nodes held.
    void assemble(const AttachmentInput &);
    // Elastic proximal solve: freeze current rigid anchors + scaled duals.
    void targets(const AttachmentInput &);
    void dual(const AttachmentInput &);
    // Merge common errors and optionally reject the final residual before either domain commits.
    // Requires a completed outer update for nonempty interfaces. Repeat finish
    // to merge late domain errors; no assembly/target mutations are allowed afterward.
    void finish(const AttachmentInput &);
    // Publish history only after finish; begin starts the next interval.
    void commit(const AttachmentInput &);
    const Storage &force_blocks() const { return forces_; }
    const Storage &target_values() const { return targets_; }
    const Storage &history() const { return history_; }
    const Storage &working_state() const { return state_; }
    // {max positional residual bits, max node update bits, completed outer iterations, 0}.
    const Storage &diagnostics() const { return diagnostics_; }
    const std::vector<unsigned> &target_nodes() const { return target_nodes_; }
    std::uint64_t resident_bytes() const;

  private:
    void validate(const AttachmentInput &, bool prepared) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    void gate(const AttachmentInput &, bool finish = false);
    unsigned bodies_ = 0, nodes_ = 0, count_ = 0, outer_updates_ = 0;
    bool prepared_ = false, targets_ready_ = false, finished_ = false;
    std::array<std::uint32_t, 5> inputs_{};
    std::vector<unsigned> target_nodes_;
    Storage definitions_, adjacency_, state_, targets_, forces_, history_, diagnostics_, control_,
        parameters_;
    std::array<sg_shader, 8> shaders_{};
    std::array<sg_pipeline, 8> pipelines_{};
};
} // namespace fidgets::physics::compute
