#pragma once
#include "../pointer.hpp"
#include "dem_grains.hpp"
#include "primitives.hpp"
namespace fidgets::physics::compute {
// One device-held pointer. Ray packets are input commands; hits/drag targets
// remain resident and publish through the world's common acceptance gate.
class WorldPointer {
  public:
    WorldPointer() = default;
    ~WorldPointer() { shutdown(); }
    WorldPointer(const WorldPointer &) = delete;
    WorldPointer &operator=(const WorldPointer &) = delete;
    bool setup(unsigned bodies, unsigned nodes, unsigned authored_joints, PointerSettings = {},
               const std::vector<std::array<unsigned, 3>> &surface_faces = {}, unsigned grains = 0, unsigned material_points = 0);
    void shutdown();
    void begin(PointerRay);
    void move(PointerRay);
    void release();
    void flush_commands();
    void prepare(const Storage &poses, const Storage &properties, const Storage &shapes, const Storage &nodes,
                 const Storage &metadata, const Storage &integration_settings,
                 const DemGrainInput *grains = nullptr, const Storage *material_points = nullptr);
    void constraints(const Storage &shapes, const Storage &edges, const Storage &definitions,
                     const Storage &joint_metadata);
    void commit(const Storage &metadata);
    const Storage &node_targets() const { return targets_; }
    const Storage &grain_targets() const { return grain_targets_; }
    // Six records: {kind,index,pick serial,last accepted command serial},
    // {local grip/offset.xyz,hit distance}, {plane normal.xyz,grain generation}, plane point,
    // {bounded target.xyz,stiffness}, {desired target.xyz,0}.
    const Storage &trial_selection() const { return trial_; }
    const Storage &selection() const { return selection_; }
    const Storage &resident_command() const { return command_; }
    std::uint64_t resident_bytes() const;

  private:
    void command(unsigned, PointerRay);
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    unsigned materials_ = 0, grains_ = 0, faces_ = 0, joints_ = 0, bodies_ = 0, nodes_ = 0, sequence_ = 0,
             pending_action_ = 0;
    std::array<Record, 6> pending_{};
    Storage grain_records_, grain_targets_;
    Storage parameters_, command_, selection_, trial_, candidates_, sort_meta_, targets_, empty_nodes_;
    Primitives sort_;
    std::array<sg_shader, 10> shaders_{};
    std::array<sg_pipeline, 10> pipelines_{};
};
} // namespace fidgets::physics::compute
