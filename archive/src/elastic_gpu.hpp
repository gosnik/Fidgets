#pragma once
#include "engine/scene_renderer.hpp"
#include "material_toys.hpp"
namespace fidgets {
class GpuElastic {
  public:
    bool setup(const ElasticToy &toy);
    void reset(const ElasticToy &toy);
    void step();
    void draw(const engine::OrbitCamera &camera, float aspect, const engine::SceneRenderer &renderer);
    void shutdown();
    bool available() const { return ready_; }
    bool held = false, pick = false;
    float kick = 0;
    engine::Vec3 origin{}, direction{};

  private:
    bool ready_ = false;
    sg_buffer buffers_[3]{};
    sg_view views_[3]{};
    sg_shader shaders_[2]{};
    sg_pipeline pipelines_[2]{};
    int node_count_ = 0, edge_count_ = 0, tet_count_ = 0, edge_colors_ = 0, tet_colors_ = 0;
};
} // namespace fidgets
