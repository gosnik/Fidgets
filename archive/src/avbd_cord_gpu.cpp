#include "avbd_cord_gpu.hpp"
#include "../shaders/avbd_cord.glsl.h"
#include <algorithm>

namespace fidgets {
static_assert(sizeof(CordNode)==sizeof(CordNode_t) && sizeof(CordEdge)==sizeof(CordEdge_t));
bool GpuAvbdCord::setup(const AvbdCord& initial) {
#if defined(FIDGETS_DISABLE_GPU_AVBD)
    (void)initial;
    return false;
#endif
    if(!sg_query_features().compute) return false;
    const auto backend=sg_query_backend();
    const sg_shader_desc* descriptions[]={cord_warm_shader_desc(backend),cord_predict_shader_desc(backend),cord_primal_shader_desc(backend),
        cord_dual_shader_desc(backend),cord_finish_shader_desc(backend),cord_display_shader_desc(backend)};
    const char* labels[]={"avbd-cord-warm","avbd-cord-predict","avbd-cord-primal","avbd-cord-dual","avbd-cord-finish","avbd-cord-display"};
    for(int i=0;i<6;++i) {
        shaders_[i]=sg_make_shader(descriptions[i]);
        sg_pipeline_desc pipeline{};
        pipeline.compute=i<5; pipeline.shader=shaders_[i]; pipeline.label=labels[i];
        if(i==5) {
            pipeline.sample_count=1;pipeline.colors[0].pixel_format=SG_PIXELFORMAT_RGBA8;pipeline.depth.pixel_format=SG_PIXELFORMAT_DEPTH;
            pipeline.layout.attrs[ATTR_cord_display_position].format=SG_VERTEXFORMAT_FLOAT3;
            pipeline.layout.attrs[ATTR_cord_display_normal].format=SG_VERTEXFORMAT_FLOAT3;
            pipeline.depth.compare=SG_COMPAREFUNC_LESS_EQUAL; pipeline.depth.write_enabled=true;
            pipeline.cull_mode=SG_CULLMODE_BACK; pipeline.face_winding=SG_FACEWINDING_CCW;
        }
        pipelines_[i]=sg_make_pipeline(&pipeline);
        if(sg_query_pipeline_state(pipelines_[i])!=SG_RESOURCESTATE_VALID) {shutdown();return false;}
    }
    reset(initial);
    ready_=sg_query_view_state(node_view_)==SG_RESOURCESTATE_VALID && sg_query_view_state(edge_view_)==SG_RESOURCESTATE_VALID;
    if(!ready_) shutdown();
    return ready_;
}
void GpuAvbdCord::reset(const AvbdCord& initial) {
    if(node_view_.id) sg_destroy_view(node_view_);
    if(edge_view_.id) sg_destroy_view(edge_view_);
    if(nodes_.id) sg_destroy_buffer(nodes_);
    if(edges_.id) sg_destroy_buffer(edges_);
    sg_buffer_desc buffer{};
    buffer.usage.storage_buffer=true; buffer.label="avbd-cord-nodes";
    buffer.data={initial.nodes.data(),sizeof(initial.nodes)}; nodes_=sg_make_buffer(&buffer);
    buffer.label="avbd-cord-edges";
    buffer.data={initial.edges.data(),sizeof(initial.edges)}; edges_=sg_make_buffer(&buffer);
    sg_view_desc view{};
    view.storage_buffer.buffer=nodes_; node_view_=sg_make_view(&view);
    view.storage_buffer.buffer=edges_; edge_view_=sg_make_view(&view);
}
void GpuAvbdCord::step(const AvbdCord& interaction) {
    if(!ready_) return;
    sg_pass pass{}; pass.compute=true; sg_begin_pass(&pass);
    const auto bind=[&](int pipeline,bool with_edges) {
        sg_apply_pipeline(pipelines_[pipeline]);
        sg_bindings bindings{};
        bindings.views[VIEW_cord_nodes]=node_view_;
        if(with_edges) bindings.views[VIEW_cord_edges]=edge_view_;
        sg_apply_bindings(&bindings);
    };
    bind(0,true); sg_dispatch(1,1,1);
    bind(1,false); sg_dispatch(1,1,1);
    for(int i=0;i<AvbdCord::iterations;++i) {
        bind(2,true);
        for(int color=0;color<2;++color) {
            cord_primal_params_t params{{interaction.target.x,interaction.target.y,interaction.target.z,interaction.held ? 1.0f : 0.0f},{float(color),0,0,0}};
            sg_apply_uniforms(UB_cord_primal_params,SG_RANGE(params));
            sg_dispatch(1,1,1);
        }
        bind(3,true); sg_dispatch(1,1,1);
    }
    bind(4,false); sg_dispatch(1,1,1);
    sg_end_pass();
}
void GpuAvbdCord::draw(const engine::OrbitCamera& camera,float aspect,sg_buffer box_mesh) {
    if(!ready_) return;
    const auto backend=sg_query_backend();
    const auto vp=camera.view_projection(aspect,backend==SG_BACKEND_GLCORE || backend==SG_BACKEND_GLES3);
    const auto eye=camera.eye();
    cord_render_params_t params{};
    std::copy(vp.m.begin(),vp.m.end(),params.view_projection);
    params.eye[0]=eye.x;params.eye[1]=eye.y;params.eye[2]=eye.z;
    sg_apply_pipeline(pipelines_[5]);
    sg_bindings bindings{};bindings.vertex_buffers[0]=box_mesh;bindings.views[VIEW_cord_render_nodes]=node_view_;
    sg_apply_bindings(&bindings);sg_apply_uniforms(UB_cord_render_params,SG_RANGE(params));
    sg_draw(0,36,AvbdCord::count-1);
}
void GpuAvbdCord::shutdown() {
    if(node_view_.id) sg_destroy_view(node_view_);
    if(edge_view_.id) sg_destroy_view(edge_view_);
    if(nodes_.id) sg_destroy_buffer(nodes_);
    if(edges_.id) sg_destroy_buffer(edges_);
    for(auto pipeline:pipelines_) if(pipeline.id) sg_destroy_pipeline(pipeline);
    for(auto shader:shaders_) if(shader.id) sg_destroy_shader(shader);
    *this={};
}
} // namespace fidgets
