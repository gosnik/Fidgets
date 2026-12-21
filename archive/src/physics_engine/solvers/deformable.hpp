#pragma once
#include "../collision/filter.hpp"
#include "maths.h"
#include <array>
#include <cstdint>
#include <vector>

namespace fidgets::physics {
struct DeformableId {
    std::uint32_t world = 0, slot = 0, generation = 0;
    bool operator==(DeformableId b) const {
        return world == b.world && slot == b.slot && generation == b.generation;
    }
};
struct DeformableNodeDesc {
    avbd::float3 position{}, velocity{};
    float mass = 1; // Zero is an explicitly fixed vertex.
};
struct DeformableDesc {
    // Explicit sphere-only or box/sphere policies. The general surface request
    // (including deformable self-contact) remains unsupported.
    enum class Collision { disabled, frictionless_spheres, frictional_spheres, surface, frictional_shapes };
    std::vector<DeformableNodeDesc> nodes;
    std::vector<std::array<std::uint32_t, 2>> edges;
    std::vector<std::array<std::uint32_t, 4>> tetrahedra;
    std::vector<std::array<std::uint32_t, 3>> surface;
    float edge_compliance = .0003f, volume_compliance = .0000001f;
    float friction = .6f; // Mixed geometrically with the rigid material coefficient.
    Collision collision = Collision::disabled;
    CollisionFilter filter;
    // Optional per-constraint materials; empty vectors use the scalar defaults.
    std::vector<float> edge_compliances, volume_compliances;
};
struct DeformableNode {
    avbd::float3 position{}, velocity{}, initial{}, predicted{};
    float inverse_mass = 0;
    avbd::float3 inertial_velocity{};
};
struct NodeTarget {
    std::uint32_t node;
    avbd::float3 position;
    float stiffness;
    avbd::float3 lambda{};
};
struct SurfaceTarget {
    std::array<std::uint32_t, 3> nodes;
    std::array<float, 3> weights;
    avbd::float3 normal;
    float limit, stiffness, lambda = 0;
    avbd::float3 tangent_position{};
    float max_tangent_multiplier = 0;
    avbd::float3 tangent_lambda{};
};
class DeformableDomain {
  public:
    struct History {
        std::vector<DeformableNode> nodes;
        std::vector<float> edges, tetrahedra;
    };
    explicit DeformableDomain(const DeformableDesc &description);
    // Optional nodal forces act once in the inertial prediction, before constraints.
    void predict(float dt, float gravity, const std::vector<avbd::float3> *forces = nullptr);
    // Every proximal solve starts from the SAME inertial prediction. It does not
    // advance time or reapply gravity when the interface iteration repeats.
    void solve(float dt, int iterations, std::vector<NodeTarget> &targets,
               std::vector<SurfaceTarget> &contacts);
    void finish(float dt, float damping);
    const std::vector<DeformableNode> &nodes() const { return nodes_; }
    const DeformableDesc &description() const { return description_; }
    void set_collision_filter(CollisionFilter filter) { description_.filter = filter; }
    bool finite_state() const;

  private:
    friend class WorldStep;
    friend class PhysicsWorld;
    History capture_history() const;
    void restore_history(const History &history) noexcept;
    struct Edge {
        std::uint32_t a, b;
        float rest, lambda, compliance;
    };
    struct Tet {
        std::array<std::uint32_t, 4> nodes;
        float rest, lambda, compliance;
    };
    DeformableDesc description_;
    std::vector<DeformableNode> nodes_;
    std::vector<Edge> edges_;
    std::vector<Tet> tets_;
};
} // namespace fidgets::physics
