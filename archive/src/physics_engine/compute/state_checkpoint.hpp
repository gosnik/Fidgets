#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Exact resident rollback of an explicitly enumerated state set. Sources must
// outlive this owner and retain their allocations until shutdown. Scratch that
// is recomputed before use need not be included; accepted histories must be.
class StateCheckpoint {
  public:
    StateCheckpoint() = default;
    StateCheckpoint(const StateCheckpoint &) = delete;
    StateCheckpoint &operator=(const StateCheckpoint &) = delete;
    ~StateCheckpoint() { shutdown(); }
    bool setup(const std::vector<const Storage *> &, const char *label = "physics-state-checkpoint");
    void shutdown();
    void save();
    const Storage &saved(const Storage &source) const;
    // Restores all sources iff metadata[0].z != 0. Metadata may itself be saved:
    // its predicate is latched before any restoration dispatch.
    void restore_if_failed(const Storage &metadata);
    std::uint64_t resident_bytes() const;

  private:
    void validate() const;
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    std::vector<const Storage *> sources_;
    std::vector<unsigned> ids_;
    std::vector<Storage> saved_;
    Storage gate_;
    bool captured_ = false;
    std::array<sg_shader, 3> shaders_{};
    std::array<sg_pipeline, 3> pipelines_{};
};
} // namespace fidgets::physics::compute
