#pragma once
#include "world.hpp"

namespace fidgets::physics {
struct PointerRay {
    avbd::float3 origin{}, direction{0, 0, -1};
    float max_distance = 1000;
};
struct PointerSettings {
    float stiffness = 350, node_radius = .08f, max_target_speed = 10;
};
PointerRay validated_pointer_ray(PointerRay);
void validate_pointer_settings(PointerSettings);
// Fixed objects occlude. Nodes use the visible node marker with configurable
// touch radius. Two-sided surface triangles occlude objects behind the mesh;
// their interiors are not draggable.
struct PointerHit {
    enum Kind : unsigned { miss, rigid, node, fixed_rigid, fixed_node, surface, grain, material } kind = miss;
    BodyId body{};
    GrainId grain_id{};
    MpmId material_id{};
    DeformableId mesh{};
    unsigned node_index = 0, face_index = 0;
    avbd::float3 point{}, local{};
    float distance = INFINITY;
};
PointerHit pick_world(const PhysicsWorld &, PointerRay, float node_radius = .08f);
class WorldPointer {
  public:
    WorldPointer() = default;
    ~WorldPointer() { release(); }
    WorldPointer(const WorldPointer &) = delete;
    WorldPointer &operator=(const WorldPointer &) = delete;
    void begin(PhysicsWorld &, PointerRay, PointerSettings = {});
    void move(PointerRay);
    void release();
    // Advance the target once before each CPU world interval.
    void advance(float dt);
    const PointerHit &selection() const { return hit_; }

  private:
    void activate(PhysicsWorld &, PointerRay, PointerSettings, PointerHit);
    PhysicsWorld *world_ = nullptr;
    PointerSettings settings_;
    PointerHit hit_;
    ConstraintId joint_;
    avbd::float3 normal_{}, target_{}, desired_{}, base_target_{};
    std::vector<WorldMpmTarget> material_targets_;
    std::vector<avbd::float3> material_offsets_;
    std::uint64_t target_step_ = UINT64_MAX;
};
} // namespace fidgets::physics
