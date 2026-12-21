#pragma once
#include "../collision/filter.hpp"
#include "../coupling/dem_contact.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace fidgets::physics {
struct GrainId {
    std::uint32_t world = 0, slot = 0, generation = 0;
    bool operator==(GrainId b) const {
        return world == b.world && slot == b.slot && generation == b.generation;
    }
};
struct GrainDesc {
    avbd::float3 position{}, velocity{}, angular_velocity{};
    avbd::quat rotation{0, 0, 0, 1};
    float radius = .06f, density = 1000;
    DemMaterial material;
    CollisionFilter filter;
};
struct GrainState {
    avbd::float3 position{}, velocity{}, angular_velocity{};
    avbd::quat rotation{0, 0, 0, 1};
    float radius = 0, mass = 0, inertia = 0;
};
struct GranularConfig {
    std::uint32_t max_grains = 16384, max_neighbors = 256, max_contacts = 262144;
    std::uint32_t max_boundary_visits = 1048576;
    float stability_fraction = .2f, max_overlap_fraction = .25f, max_travel_fraction = .125f;
};
struct GranularStatistics {
    std::uint32_t contacts = 0, candidate_visits = 0, boundary_visits = 0, retained_histories = 0;
    float elastic_energy = 0, maximum_overlap = 0, minimum_radius = 0;
    avbd::float3 boundary_impulse{}, boundary_angular_impulse{};
};
// Internal CPU storage. A grain has one authoritative pose/velocity/inertia.
struct GrainSlot {
    GrainState state;
    DemMaterial material;
    CollisionFilter filter;
    std::uint32_t generation = 1;
    bool alive = false;
};
struct GranularContact {
    // {grain slot,generation,B kind (0 grain/1 rigid/2 mesh),B slot,generation,
    // feature vertex/box IDs (3),surface side}. World identity is owned by the container.
    std::array<std::uint32_t, 9> key{};
    avbd::float3 point{}, impulse{};
    DemHistory history;
};
struct GranularStorage {
    std::vector<GrainSlot> slots;
    std::vector<GranularContact> contacts;
    GranularStatistics statistics;
};
void validate_granular_config(GranularConfig);
GrainState make_grain_state(const GrainDesc &);
} // namespace fidgets::physics
