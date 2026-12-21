#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
struct RigidActivityConfig {
    bool sleeping = false, indirect = true, force_awake = false;
    float linear_threshold = .01f, angular_threshold = .01f, delay = .5f;
    bool pointer_enabled = false;
};
// Bounded GPU island formation, wake propagation and active-body compaction.
// Authoritative body modes/masses remain unchanged. Only the private solver's
// properties and velocity modes are masked, and modes are restored before commit.
class RigidActivity {
  public:
    ~RigidActivity() { shutdown(); }
    bool setup(unsigned bodies, RigidActivityConfig);
    void shutdown();
    bool indirect_enabled() const { return indirect_; }
    bool ready() const { return properties_.count() != 0; }
    void prepare(const Storage &properties, const Storage &velocity,
                 const Storage &joint_edges, const Storage &contacts,
                 const Storage &contact_metadata, const Storage &metadata,
                 const Storage &live_commands, const Storage *settings = nullptr,
                 const Storage *pointer_selection = nullptr);
    void finish(const Storage &velocity, const Storage &metadata, const Storage &settings);
    const Storage &properties() const { return properties_; }
    // Record 0: {indirect groups x,y,z, active dynamic bodies}.
    // Record 3: {dynamic bodies, awake bodies, sleeping bodies, island count}.
    const Storage &state() const { return state_; }
    std::uint64_t resident_bytes() const {
        return std::uint64_t(state_.count() + properties_.count() + inactive_pointer_.count()) * sizeof(Record);
    }
  private:
    bool indirect_ = false;
    bool pointer_enabled_ = false;
    Storage state_, properties_, inactive_pointer_;
    std::array<sg_shader, 5> shaders_{};
    std::array<sg_pipeline, 5> pipelines_{};
};
}
