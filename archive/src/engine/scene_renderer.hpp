#pragma once
#include "../material_toys.hpp"
#include "../physics_engine/compute/primitives.hpp"
#include "../physics_engine/compute/mpm_surface_field.hpp"
#include "../physics_engine/compute/mpm_surface_mesh.hpp"
#include "../physics_engine/scene.hpp"
#include "orbit_camera.hpp"
#include "sokol_gfx.h"
#include <vector>

namespace fidgets::engine {
struct BoxInstance {
    Vec3 position;
    Quat rotation;
    Vec3 size;
    std::array<float, 4> color;
};
class SceneRenderer {
  public:
    bool setup();
    // Called within a Sokol render pass with a depth attachment. Viewport and
    // scissor are supplied by the host; the renderer knows nothing about ImGui.
    void begin(const OrbitCamera &camera, float aspect);
    void box(const BoxInstance &instance);
    void mesh(int mesh, const BoxInstance &instance, float roughness = .3f, int texture = 1);
    void skin(const std::vector<SurfaceVertex> &vertices, std::array<float, 4> color, float roughness = .2f);
    // Direct device state rendering; call after end() within the same render pass.
    // Visual connector between accepted body centres; does not add a constraint.
    void device_connector(const physics::compute::Storage &poses, const physics::compute::Storage &previous,
                          const physics::compute::Storage &shapes, unsigned a, unsigned b,
                          float diameter, float interpolation = 1.f);
    void device_rigids(const physics::compute::Storage &poses, const physics::compute::Storage &previous,
                       const physics::compute::Storage &shapes, float interpolation = 1);
    bool setup_device_visuals(const std::vector<physics::compute::Record> &v) { device_visuals_.shutdown();return v.empty()||device_visuals_.setup(v.size(),"physics-state-world-visuals",v.data()); }
    void device_constraints(const physics::compute::Storage &,const physics::compute::Storage &,const physics::compute::Storage &,const physics::compute::Storage &,const physics::compute::Storage &);
    void device_grains(const physics::compute::Storage &spheres, const physics::compute::Storage &previous,
                       const physics::compute::Storage &rotations,
                       const physics::compute::Storage &identities, const physics::compute::Storage &metadata,
                       float interpolation = 1);
    void device_mpm(const physics::compute::Storage &points,
                    const physics::compute::Storage &previous,
                    const physics::compute::Storage &metadata, float interpolation = 1);
    bool setup_device_mpm(const physics::SceneMpm &material,
                          const physics::compute::MpmSurfaceGrid *visual_grid = nullptr);
    void clear_device_mpm();
    // Outside a render pass, after simulation; no particle/count readback.
    void prepare_device_mpm(const physics::compute::Storage &points,
                            const physics::compute::Storage &metadata);
    bool supports_mpm_transparency()const{return mpm_oit_pipeline_.id!=0;}
    void device_mpm_surface(bool translucent=false);
    void composite_mpm_transparency(sg_view accumulation,sg_view weight);
    // Explicit visual topology upload/reset, separate from simulation ownership.
    bool setup_device_elastics(const std::vector<physics::SceneDeformable> &meshes);
    void clear_device_elastics();
    void device_elastics(const physics::compute::Storage &nodes, const physics::compute::Storage &previous,
                         float interpolation = 1);
    void end();
    void shutdown();
    sg_buffer box_mesh() const { return vertices_; }
    sg_buffer component_mesh(int index) const { return meshes_[index]; }
    int component_count(int index) const { return counts_[index]; }

  private:
    sg_buffer vertices_{};
    std::array<sg_buffer, 8> meshes_{};
    std::array<int, 8> counts_{};
    sg_buffer instances_{};
    sg_image texture_{};
    sg_view texture_view_{};
    sg_sampler sampler_{};
    sg_shader shader_{};
    sg_shader device_shader_{};
    sg_pipeline device_pipeline_{};
    physics::compute::MpmSurfaceField mpm_field_;
    physics::compute::MpmSurfaceMesh mpm_mesh_;
    sg_shader mpm_oit_shader_{},oit_resolve_shader_{};
    sg_pipeline mpm_oit_pipeline_{},oit_resolve_pipeline_{};
    sg_shader mpm_surface_shader_{};
    sg_pipeline mpm_surface_pipeline_{};
    sg_shader mpm_device_shader_{};
    sg_pipeline mpm_device_pipeline_{};
    sg_shader grain_device_shader_{};
    sg_pipeline grain_device_pipeline_{};
    sg_shader elastic_device_shader_{};
    sg_pipeline elastic_device_pipeline_{};
    physics::compute::Storage elastic_visuals_,device_visuals_;
    std::array<unsigned, 3> elastic_counts_{};
    sg_pipeline pipeline_{}, transparent_{}, transparent_skin_{};
    struct Instance {
        Mat4 model;
        std::array<float, 4> color, material;
    };
    struct Draw {
        int mesh;
        Instance instance;
        float distance;
    };
    std::vector<Draw> draws_;
    Mat4 view_projection_{};
    Vec3 eye_{};
};
} // namespace fidgets::engine
