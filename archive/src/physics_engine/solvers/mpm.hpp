#pragma once
#include "maths.h"
#include <array>
#include <cstdint>
#include <vector>

namespace fidgets::physics {
class WorldStep;
struct MpmId {
    std::uint32_t world = 0, slot = 0, generation = 0;
    bool operator==(MpmId b) const {
        return world == b.world && slot == b.slot && generation == b.generation;
    }
};
struct MpmMaterial {
    float shear_modulus = 8, lame_lambda = 45, relaxation_rate = .65f;
};
struct MpmPoint {
    avbd::float3 position{}, velocity{};
    avbd::float3x3 affine{}, strain = avbd::diagonal(1, 1, 1);
    float mass = 1, rest_volume = 1, volume_ratio = 1;
    MpmMaterial material;
};
struct MpmGridDescription {
    avbd::float3 origin{};
    std::array<unsigned, 3> size{16, 16, 16};
    float spacing = .2f;
};
struct MpmGridNode {
    float mass = 0;
    avbd::float3 momentum{}, velocity{};
};
// CPU reference for the portable sorted-contribution APIC/MPM stages. It owns
// no clock or implicit walls. The caller supplies time, gravity and grid
// impulses. PhysicsWorld owns transactional instances; GPU execution and
// material contact adapters remain separate work.
class MpmDomain {
  public:
    MpmDomain(MpmGridDescription, std::vector<MpmPoint>);
    void particle_to_grid(float dt);
    void update_grid(avbd::float3 acceleration, float damping = 0);
    void apply_grid_impulse(unsigned node, avbd::float3 impulse);
    void apply_particle_impulse(unsigned point, avbd::float3 impulse);
    const MpmGridDescription &description() const { return description_; }
    void grid_to_particle(float damping = 0);
    void commit();
    void rollback() noexcept;
    void step(float dt, avbd::float3 acceleration, float damping = 0);
    const std::vector<MpmPoint> &points() const { return points_; }
    const std::vector<MpmGridNode> &grid() const { return grid_; }
    float grid_spacing() const { return description_.spacing; }
    avbd::float3 grid_position(unsigned node) const;
    float timestep_limit() const;

  private:
    friend class WorldStep;
    std::vector<MpmPoint> capture_history() const;
    void restore_history(const std::vector<MpmPoint> &) noexcept;
    enum class Phase { idle, scattered, updated, proposed };
    struct Contribution {
        unsigned node, order;
        float mass;
        avbd::float3 momentum;
    };
    struct Sample {
        unsigned node;
        float weight;
        avbd::float3 delta;
    };
    std::array<Sample, 27> stencil(avbd::float3) const;
    void validate(const MpmPoint &) const;
    void phase(Phase) const;
    MpmGridDescription description_;
    std::vector<MpmPoint> points_, proposed_;
    std::vector<MpmGridNode> grid_;
    std::vector<Contribution> contributions_;
    Phase phase_ = Phase::idle;
    float dt_ = 0;
};
} // namespace fidgets::physics
