#pragma once
#include "avbd_cord.hpp"
#include "engine/orbit_camera.hpp"
#include "sokol_gfx.h"

namespace fidgets {
class GpuAvbdCord {
public:
    bool setup(const AvbdCord& initial);
    void reset(const AvbdCord& initial);
    void step(const AvbdCord& interaction);
    void draw(const engine::OrbitCamera& camera,float aspect,sg_buffer box_mesh);
    void shutdown();
    bool available() const {return ready_;}
private:
    bool ready_=false;
    sg_buffer nodes_{},edges_{};
    sg_view node_view_{},edge_view_{};
    sg_pipeline pipelines_[6]{};
    sg_shader shaders_[6]{};
};
} // namespace fidgets
