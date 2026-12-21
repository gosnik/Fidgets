#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
struct DemContactInput {
    // Two records/contact: normal.xyz,overlap; relative contact velocity.xyz,twist rate.
    const Storage &kinematics;
    // Two records/contact: kn,kt,cn,ct; friction,0,0,0.
    const Storage &materials;
    // Two records/contact: normal.xyz,UINT active; tangential displacement.xyz,0.
    const Storage &history;
    // One FP32 dt record; metadata {capacity,active prefix,error,0}.
    const Storage &settings, &metadata;
};
class DemContacts {
  public:
    DemContacts() = default;
    ~DemContacts() { shutdown(); }
    DemContacts(const DemContacts &) = delete;
    DemContacts &operator=(const DemContacts &) = delete;
    bool setup(unsigned capacity);
    void shutdown();
    // Evaluate against the saved interval history, without changing it.
    void evaluate(const DemContactInput &);
    // The caller merges all domain failures into this common gate first.
    void commit(const Storage &history, const Storage &metadata);
    const Storage &forces() const { return forces_; } // Fx,Fy,Fz,normal force.
    const Storage &trial_history() const { return history_; }
    const Storage &diagnostics() const { return diagnostics_; } // FP32 energy,UINT sliding,0,0.
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    unsigned capacity_ = 0;
    sg_buffer evaluated_history_{}, evaluated_metadata_{};
    Storage control_, forces_, history_, diagnostics_;
    std::array<sg_shader, 3> shaders_{};
    std::array<sg_pipeline, 3> pipelines_{};
};
} // namespace fidgets::physics::compute
