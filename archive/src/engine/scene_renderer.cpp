#include "scene_renderer.hpp"
#include "render_target.hpp"
#include "../../shaders/oit_resolve.glsl.h"
#include "../../assets/components.hpp"
#include "../../shaders/elastic_world_display.glsl.h"
#include "../../shaders/grain_world_display.glsl.h"
#include "../../shaders/mpm_world_display.glsl.h"
#include "../../shaders/mpm_surface_display.glsl.h"
#include "../../shaders/rigid_world_display.glsl.h"
#include "../../shaders/scene.glsl.h"
#include <algorithm>

namespace fidgets::engine {
bool SceneRenderer::setup() {
    struct Vertex {
        Vec3 position, normal;
    };
    std::array<Vertex, 36> vertices;
    const Vec3 normals[] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    const int corners[][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, -1}, {1, 1}, {-1, 1}};
    int index = 0;
    for (const auto n : normals) {
        const Vec3 u = std::abs(n.z) > .5f ? Vec3{1, 0, 0} : normalized(cross({0, 0, 1}, n)), v = cross(n, u);
        for (auto &c : corners)
            vertices[index++] = {n * .5f + u * (c[0] * .5f) + v * (c[1] * .5f), n};
    }
    sg_buffer_desc buffer{};
    buffer.data = {vertices.data(), sizeof(vertices)};
    vertices_ = sg_make_buffer(&buffer);
    const sg_range data[] = {SG_RANGE(assets::block), SG_RANGE(assets::ball), SG_RANGE(assets::rod),
                             SG_RANGE(assets::link),  SG_RANGE(assets::bowl), SG_RANGE(assets::gear12),
                             SG_RANGE(assets::gear20)};
    for (int i = 0; i < 7; ++i) {
        buffer.data = data[i];
        meshes_[i] = sg_make_buffer(&buffer);
        counts_[i] = int(data[i].size / sizeof(assets::Vertex));
    }
    buffer = {};
    buffer.size = sizeof(SurfaceVertex) * 180000;
    buffer.usage.write_transient = true;
    meshes_[7] = sg_make_buffer(&buffer);
    buffer.size = sizeof(Instance) * 10000;
    instances_ = sg_make_buffer(&buffer);
    sg_image_desc image{};
    image.width = image.height = 64;
    image.pixel_format = SG_PIXELFORMAT_RGBA8;
    image.data.mip_levels[0] = SG_RANGE(assets::texture);
    texture_ = sg_make_image(&image);
    sg_view_desc view{};
    view.texture.image = texture_;
    texture_view_ = sg_make_view(&view);
    sg_sampler_desc sampler{};
    sampler.min_filter = sampler.mag_filter = SG_FILTER_LINEAR;
    sampler.wrap_u = sampler.wrap_v = SG_WRAP_REPEAT;
    sampler_ = sg_make_sampler(&sampler);
    shader_ = sg_make_shader(scene_shader_desc(sg_query_backend()));
    sg_pipeline_desc pipeline{};
    pipeline.shader = shader_;
    pipeline.sample_count = 1;
    pipeline.colors[0].pixel_format = SG_PIXELFORMAT_RGBA8;
    pipeline.depth.pixel_format = SG_PIXELFORMAT_DEPTH;
    pipeline.layout.buffers[0].stride = sizeof(assets::Vertex);
    pipeline.layout.attrs[ATTR_scene_position] = {0, 0, SG_VERTEXFORMAT_FLOAT3};
    pipeline.layout.attrs[ATTR_scene_normal] = {0, 12, SG_VERTEXFORMAT_FLOAT3};
    pipeline.layout.attrs[ATTR_scene_texcoord] = {0, 24, SG_VERTEXFORMAT_FLOAT2};
    pipeline.layout.buffers[1].stride = sizeof(Instance);
    pipeline.layout.buffers[1].step_func = SG_VERTEXSTEP_PER_INSTANCE;
    pipeline.layout.attrs[ATTR_scene_model0] = {1, 0, SG_VERTEXFORMAT_FLOAT4};
    pipeline.layout.attrs[ATTR_scene_model1] = {1, 16, SG_VERTEXFORMAT_FLOAT4};
    pipeline.layout.attrs[ATTR_scene_model2] = {1, 32, SG_VERTEXFORMAT_FLOAT4};
    pipeline.layout.attrs[ATTR_scene_model3] = {1, 48, SG_VERTEXFORMAT_FLOAT4};
    pipeline.layout.attrs[ATTR_scene_tint] = {1, 64, SG_VERTEXFORMAT_FLOAT4};
    pipeline.layout.attrs[ATTR_scene_material] = {1, 80, SG_VERTEXFORMAT_FLOAT4};
    pipeline.depth.compare = SG_COMPAREFUNC_LESS_EQUAL;
    pipeline.depth.write_enabled = true;
    pipeline.cull_mode = SG_CULLMODE_BACK;
    pipeline.face_winding = SG_FACEWINDING_CCW;
    pipeline_ = sg_make_pipeline(&pipeline);
    pipeline.depth.write_enabled = false;
    pipeline.cull_mode = SG_CULLMODE_NONE;
    auto &blend = pipeline.colors[0].blend;
    blend.enabled = true;
    blend.src_factor_rgb = SG_BLENDFACTOR_SRC_ALPHA;
    blend.dst_factor_rgb = SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    blend.src_factor_alpha = SG_BLENDFACTOR_ONE;
    blend.dst_factor_alpha = SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    transparent_ = sg_make_pipeline(&pipeline);
    pipeline.cull_mode = SG_CULLMODE_BACK;
    transparent_skin_ = sg_make_pipeline(&pipeline);
    if (sg_query_features().compute) {
        device_shader_ = sg_make_shader(rigid_world_display_shader_desc(sg_query_backend()));
        sg_pipeline_desc p{};
        p.shader = device_shader_;
        p.sample_count = 1;
        p.colors[0].pixel_format = SG_PIXELFORMAT_RGBA8;
        p.depth.pixel_format = SG_PIXELFORMAT_DEPTH;
        p.layout.buffers[0].stride = sizeof(assets::Vertex);
        p.layout.attrs[ATTR_rigid_world_display_position] = {0, 0, SG_VERTEXFORMAT_FLOAT3};
        p.layout.attrs[ATTR_rigid_world_display_normal] = {0, 12, SG_VERTEXFORMAT_FLOAT3};
        p.layout.attrs[ATTR_rigid_world_display_texcoord] = {0, 24, SG_VERTEXFORMAT_FLOAT2};
        p.depth.compare = SG_COMPAREFUNC_LESS_EQUAL;
        p.depth.write_enabled = true;
        p.cull_mode = SG_CULLMODE_BACK;
        p.face_winding = SG_FACEWINDING_CCW;
        device_pipeline_ = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(device_pipeline_) != SG_RESOURCESTATE_VALID)
            return false;
        grain_device_shader_ = sg_make_shader(grain_world_display_shader_desc(sg_query_backend()));
        p.shader = grain_device_shader_;
        p.label = "grain-world-display";
        p.layout.attrs[ATTR_grain_world_display_position] = {0, 0, SG_VERTEXFORMAT_FLOAT3};
        p.layout.attrs[ATTR_grain_world_display_normal] = {0, 12, SG_VERTEXFORMAT_FLOAT3};
        p.layout.attrs[ATTR_grain_world_display_texcoord] = {0, 24, SG_VERTEXFORMAT_FLOAT2};
        grain_device_pipeline_ = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(grain_device_pipeline_) != SG_RESOURCESTATE_VALID)
            return false;
        mpm_device_shader_ = sg_make_shader(mpm_world_display_shader_desc(sg_query_backend()));
        p.shader = mpm_device_shader_;
        p.label = "mpm-world-display";
        p.layout.attrs[ATTR_mpm_world_display_position] = {0, 0, SG_VERTEXFORMAT_FLOAT3};
        p.layout.attrs[ATTR_mpm_world_display_normal] = {0, 12, SG_VERTEXFORMAT_FLOAT3};
        p.layout.attrs[ATTR_mpm_world_display_texcoord] = {0, 24, SG_VERTEXFORMAT_FLOAT2};
        mpm_device_pipeline_ = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(mpm_device_pipeline_) != SG_RESOURCESTATE_VALID)
            return false;
        mpm_surface_shader_ = sg_make_shader(mpm_surface_display_shader_desc(sg_query_backend()));
        auto surface_pipeline = p;
        surface_pipeline.shader = mpm_surface_shader_;
        surface_pipeline.layout = {};
        surface_pipeline.label = "mpm-surface-display";
        mpm_surface_pipeline_ = sg_make_pipeline(&surface_pipeline);
        if (sg_query_pipeline_state(mpm_surface_pipeline_) != SG_RESOURCESTATE_VALID)
            return false;
        if (RenderTarget::supports_transparency()) {
            mpm_oit_shader_=sg_make_shader(mpm_surface_oit_shader_desc(sg_query_backend()));
            auto oit=surface_pipeline;oit.shader=mpm_oit_shader_;oit.label="mpm-surface-oit";
            oit.color_count=2;oit.depth.write_enabled=false;oit.cull_mode=SG_CULLMODE_NONE;
            oit.colors[0].pixel_format=SG_PIXELFORMAT_RGBA16F;
            auto &blend=oit.colors[0].blend;blend.enabled=true;
            blend.src_factor_rgb=SG_BLENDFACTOR_ONE;blend.dst_factor_rgb=SG_BLENDFACTOR_ONE;
            blend.src_factor_alpha=SG_BLENDFACTOR_ZERO;blend.dst_factor_alpha=SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
            oit.colors[1]=oit.colors[0];oit.colors[1].pixel_format=SG_PIXELFORMAT_R16F;
            mpm_oit_pipeline_=sg_make_pipeline(&oit);
            oit_resolve_shader_=sg_make_shader(oit_resolve_shader_desc(sg_query_backend()));
            auto resolve=surface_pipeline;resolve.shader=oit_resolve_shader_;resolve.label="mpm-oit-resolve";
            resolve.depth.compare=SG_COMPAREFUNC_ALWAYS;resolve.depth.write_enabled=false;resolve.cull_mode=SG_CULLMODE_NONE;
            auto &composite=resolve.colors[0].blend;composite.enabled=true;
            composite.src_factor_rgb=SG_BLENDFACTOR_SRC_ALPHA;composite.dst_factor_rgb=SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
            composite.src_factor_alpha=SG_BLENDFACTOR_ONE;composite.dst_factor_alpha=SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
            oit_resolve_pipeline_=sg_make_pipeline(&resolve);
            if(sg_query_pipeline_state(mpm_oit_pipeline_)!=SG_RESOURCESTATE_VALID || sg_query_pipeline_state(oit_resolve_pipeline_)!=SG_RESOURCESTATE_VALID)return false;
        }
        elastic_device_shader_ = sg_make_shader(elastic_world_display_shader_desc(sg_query_backend()));
        p.shader = elastic_device_shader_;
        p.layout.attrs[ATTR_elastic_world_display_position] = {0, 0, SG_VERTEXFORMAT_FLOAT3};
        p.layout.attrs[ATTR_elastic_world_display_normal] = {0, 12, SG_VERTEXFORMAT_FLOAT3};
        p.layout.attrs[ATTR_elastic_world_display_texcoord] = {0, 24, SG_VERTEXFORMAT_FLOAT2};
        p.cull_mode = SG_CULLMODE_NONE;
        p.label = "elastic-world-display";
        elastic_device_pipeline_ = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(elastic_device_pipeline_) != SG_RESOURCESTATE_VALID)
            return false;
    }
    return sg_query_pipeline_state(pipeline_) == SG_RESOURCESTATE_VALID &&
           sg_query_pipeline_state(transparent_) == SG_RESOURCESTATE_VALID;
}
void SceneRenderer::begin(const OrbitCamera &camera, float aspect) {
    const auto backend = sg_query_backend();
    view_projection_ =
        camera.view_projection(aspect, backend == SG_BACKEND_GLCORE || backend == SG_BACKEND_GLES3);
    eye_ = camera.eye();
    draws_.clear();
}
void SceneRenderer::box(const BoxInstance &instance) { mesh(0, instance); }
void SceneRenderer::mesh(int mesh_id, const BoxInstance &instance, float roughness, int texture) {
    if (draws_.size() >= 10000 || mesh_id < 0 || mesh_id >= 8)
        return;
    const auto delta = instance.position - eye_;
    draws_.push_back({mesh_id,
                      {transform(instance.position, instance.rotation, instance.size),
                       instance.color,
                       {roughness, float(texture), texture == 0 ? 3.0f : 2.0f, 0}},
                      dot(delta, delta)});
}
void SceneRenderer::skin(const std::vector<SurfaceVertex> &vertices, std::array<float, 4> color,
                         float roughness) {
    counts_[7] = std::min(int(vertices.size()), 180000);
    counts_[7] -= counts_[7] % 3;
    if (counts_[7] == 0)
        return;
    std::vector<int> order(counts_[7] / 3);
    for (int i = 0; i < int(order.size()); ++i)
        order[i] = i;
    if (color[3] < .999f)
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const auto center = [&](int i) {
                auto p =
                    (vertices[i * 3].position + vertices[i * 3 + 1].position + vertices[i * 3 + 2].position) /
                    3;
                auto d = Vec3{p.x, p.y, p.z} - eye_;
                return dot(d, d);
            };
            return center(a) > center(b);
        });
    std::vector<SurfaceVertex> sorted;
    sorted.reserve(counts_[7]);
    for (int i : order)
        for (int j = 0; j < 3; ++j)
            sorted.push_back(vertices[i * 3 + j]);
    const sg_range data{sorted.data(), sorted.size() * sizeof(SurfaceVertex)};
    sg_write_buffer_desc write{};
    write.dst.buffer = meshes_[7];
    write.src.data = data;
    sg_write_buffer_transient(&write);
    mesh(7, {{}, {}, {1, 1, 1}, color}, roughness, 1);
}
void SceneRenderer::end() {
    if (draws_.empty())
        return;
    std::stable_sort(draws_.begin(), draws_.end(), [](const Draw &a, const Draw &b) {
        bool ta = a.instance.color[3] < .999f, tb = b.instance.color[3] < .999f;
        if (ta != tb)
            return !ta;
        return ta ? a.distance > b.distance : a.mesh < b.mesh;
    });
    std::vector<Instance> instances;
    instances.reserve(draws_.size());
    for (auto &d : draws_)
        instances.push_back(d.instance);
    sg_range data{instances.data(), instances.size() * sizeof(Instance)};
    sg_write_buffer_desc write{};
    write.dst.buffer = instances_;
    write.src.data = data;
    sg_write_buffer_transient(&write);
    scene_params_t params{};
    std::copy(view_projection_.m.begin(), view_projection_.m.end(), params.view_projection);
    params.eye[0] = eye_.x;
    params.eye[1] = eye_.y;
    params.eye[2] = eye_.z;
    for (size_t i = 0; i < draws_.size();) {
        bool transparent = draws_[i].instance.color[3] < .999f;
        size_t end = i + 1;
        while (end < draws_.size() && draws_[end].mesh == draws_[i].mesh &&
               (draws_[end].instance.color[3] < .999f) == transparent)
            ++end;
        sg_apply_pipeline(transparent ? (draws_[i].mesh == 7 ? transparent_skin_ : transparent_) : pipeline_);
        sg_bindings bindings{};
        bindings.vertex_buffers[0] = meshes_[draws_[i].mesh];
        bindings.vertex_buffers[1] = instances_;
        bindings.vertex_buffer_offsets[1] = int(i * sizeof(Instance));
        bindings.views[VIEW_material_texture] = texture_view_;
        bindings.samplers[SMP_material_sampler] = sampler_;
        sg_apply_bindings(&bindings);
        sg_apply_uniforms(UB_scene_params, SG_RANGE(params));
        sg_draw(0, counts_[draws_[i].mesh], int(end - i));
        i = end;
    }
}
void SceneRenderer::device_rigids(const physics::compute::Storage &poses,
                                  const physics::compute::Storage &previous,
                                  const physics::compute::Storage &shapes, float interpolation) {
    if (!device_pipeline_.id || poses.count() != 2 * shapes.count() || previous.count() != poses.count())
        return;
    world_display_params_t params{};
    std::copy(view_projection_.m.begin(), view_projection_.m.end(), params.view_projection);
    params.eye[0] = eye_.x;
    params.eye[1] = eye_.y;
    params.eye[2] = eye_.z;
    params.draw_settings[1] = std::clamp(interpolation, 0.f, 1.f);
    for (unsigned kind = 0; kind < (device_visuals_.count()?7u:2u); ++kind) {
        const int mesh = device_visuals_.count()?int(kind):kind == 0 ? 1 : 0;
        params.draw_settings[0] = device_visuals_.count()?float(10+kind):float(kind);
        sg_apply_pipeline(device_pipeline_);
        sg_bindings b{};
        b.vertex_buffers[0] = meshes_[mesh];
        b.views[VIEW_display_poses] = poses.view();
        b.views[VIEW_display_previous] = previous.view();
        b.views[VIEW_display_shapes] = shapes.view();
        b.views[VIEW_display_visuals] = device_visuals_.count()?device_visuals_.view():shapes.view();
        b.views[VIEW_display_edges] = shapes.view();b.views[VIEW_display_definitions] = shapes.view();
        b.views[VIEW_world_material_texture] = texture_view_;
        b.samplers[SMP_world_material_sampler] = sampler_;
        sg_apply_bindings(&b);
        sg_apply_uniforms(UB_world_display_params, SG_RANGE(params));
        sg_draw(0, counts_[mesh], int(shapes.count()));
    }
}
void SceneRenderer::device_connector(const physics::compute::Storage &poses,
                                     const physics::compute::Storage &previous,
                                     const physics::compute::Storage &shapes,
                                     unsigned a, unsigned b, float diameter, float interpolation) {
    if (!device_pipeline_.id || poses.count() != 2 * shapes.count() ||
        previous.count() != poses.count() || a >= shapes.count() || b >= shapes.count() ||
        a == b || !std::isfinite(diameter) || diameter <= 0) return;
    world_display_params_t params{};
    std::copy(view_projection_.m.begin(), view_projection_.m.end(), params.view_projection);
    params.eye[0]=eye_.x; params.eye[1]=eye_.y; params.eye[2]=eye_.z;
    params.draw_settings[0]=2;
    params.draw_settings[1]=std::clamp(interpolation,0.f,1.f);
    params.draw_settings[2]=float(a); params.draw_settings[3]=float(b);
    params.link_settings[0]=diameter;
    sg_apply_pipeline(device_pipeline_);
    sg_bindings bindings{};
    bindings.vertex_buffers[0]=meshes_[2];
    bindings.views[VIEW_display_poses]=poses.view();
    bindings.views[VIEW_display_previous]=previous.view();
    bindings.views[VIEW_display_shapes]=shapes.view();
    bindings.views[VIEW_display_visuals]=shapes.view();bindings.views[VIEW_display_edges]=shapes.view();bindings.views[VIEW_display_definitions]=shapes.view();
    bindings.views[VIEW_world_material_texture]=texture_view_;
    bindings.samplers[SMP_world_material_sampler]=sampler_;
    sg_apply_bindings(&bindings);
    sg_apply_uniforms(UB_world_display_params,SG_RANGE(params));
    sg_draw(0,counts_[2],1);
}
void SceneRenderer::device_constraints(const physics::compute::Storage &poses,const physics::compute::Storage &previous,const physics::compute::Storage &shapes,const physics::compute::Storage &edges,const physics::compute::Storage &definitions){
    if(!device_pipeline_.id||!edges.count())return;
    world_display_params_t p{};std::copy(view_projection_.m.begin(),view_projection_.m.end(),p.view_projection);p.eye[0]=eye_.x;p.eye[1]=eye_.y;p.eye[2]=eye_.z;p.draw_settings[0]=4;p.draw_settings[1]=1;p.link_settings[0]=.045f;
    sg_apply_pipeline(device_pipeline_);sg_bindings b{};b.vertex_buffers[0]=meshes_[2];
    b.views[VIEW_display_poses]=poses.view();b.views[VIEW_display_previous]=previous.view();b.views[VIEW_display_shapes]=shapes.view();b.views[VIEW_display_visuals]=shapes.view();b.views[VIEW_display_edges]=edges.view();b.views[VIEW_display_definitions]=definitions.view();b.views[VIEW_world_material_texture]=texture_view_;b.samplers[SMP_world_material_sampler]=sampler_;
    sg_apply_bindings(&b);sg_apply_uniforms(UB_world_display_params,SG_RANGE(p));sg_draw(0,counts_[2],edges.count());
}
void SceneRenderer::device_grains(const physics::compute::Storage &spheres,
                                  const physics::compute::Storage &previous,
                                  const physics::compute::Storage &rotations,
                                  const physics::compute::Storage &identities,
                                  const physics::compute::Storage &metadata, float interpolation) {
    const unsigned n = spheres.count();
    if (!n || !grain_device_pipeline_.id || previous.count() != n || rotations.count() != n ||
        identities.count() != n || metadata.count() != 1)
        return;
    grain_display_params_t params{};
    std::copy(view_projection_.m.begin(), view_projection_.m.end(), params.view_projection);
    params.eye[0] = eye_.x;
    params.eye[1] = eye_.y;
    params.eye[2] = eye_.z;
    params.draw_settings[0] = std::clamp(interpolation, 0.f, 1.f);
    sg_apply_pipeline(grain_device_pipeline_);
    sg_bindings b{};
    b.vertex_buffers[0] = meshes_[1];
    b.views[VIEW_grain_display_spheres] = spheres.view();
    b.views[VIEW_grain_display_previous] = previous.view();
    b.views[VIEW_grain_display_rotations] = rotations.view();
    b.views[VIEW_grain_display_identities] = identities.view();
    b.views[VIEW_grain_display_metadata] = metadata.view();
    b.views[VIEW_grain_material_texture] = texture_view_;
    b.samplers[SMP_grain_material_sampler] = sampler_;
    sg_apply_bindings(&b);
    sg_apply_uniforms(UB_grain_display_params, SG_RANGE(params));
    sg_draw(0, counts_[1], int(n));
}
bool SceneRenderer::setup_device_mpm(const physics::SceneMpm &material,
                                      const physics::compute::MpmSurfaceGrid *visual_grid) {
    clear_device_mpm();
    physics::compute::MpmSurfaceGrid grid;
    grid.origin = material.grid.origin;
    for (unsigned i=0;i<3;++i) grid.size[i]=(material.grid.size[i]-1)*3+1;
    grid.spacing=material.grid.spacing/3;
    grid.support=material.grid.spacing*.75f;
    if (visual_grid) grid=*visual_grid;
    if (!mpm_surface_pipeline_.id ||
        !mpm_field_.setup(std::max(1u,unsigned(material.points.size())),grid) ||
        !mpm_mesh_.setup(grid.size,.2f)) {
        clear_device_mpm();
        return false;
    }
    return true;
}
void SceneRenderer::clear_device_mpm() {mpm_mesh_.shutdown();mpm_field_.shutdown();}
void SceneRenderer::prepare_device_mpm(const physics::compute::Storage &points,
                                       const physics::compute::Storage &metadata) {
    if (!mpm_mesh_.vertices().count()) return;
    mpm_field_.build(points,metadata);
    mpm_mesh_.build(mpm_field_.field(),mpm_field_.metadata(),mpm_field_.geometry());
}
void SceneRenderer::device_mpm_surface(bool translucent) {
    if (!mpm_mesh_.vertices().count() || !mpm_surface_pipeline_.id) return;
    mpm_surface_params_t params{};
    std::copy(view_projection_.m.begin(),view_projection_.m.end(),params.view_projection);
    params.eye[0]=eye_.x;params.eye[1]=eye_.y;params.eye[2]=eye_.z;
    params.eye[3]=translucent?.35f:1.f;
    sg_apply_pipeline(translucent?mpm_oit_pipeline_:mpm_surface_pipeline_);
    sg_bindings b{};
    b.views[VIEW_mpm_surface_vertices]=mpm_mesh_.vertices().view();
    b.views[VIEW_mpm_surface_metadata]=mpm_mesh_.metadata().view();
    b.views[VIEW_mpm_surface_material_texture]=texture_view_;
    b.samplers[SMP_mpm_surface_material_sampler]=sampler_;
    sg_apply_bindings(&b);
    sg_apply_uniforms(UB_mpm_surface_params,SG_RANGE(params));
    sg_draw(0,int(mpm_mesh_.vertices().count()/2),1);
}
void SceneRenderer::composite_mpm_transparency(sg_view accumulation,sg_view weight){
    sg_apply_pipeline(oit_resolve_pipeline_);sg_bindings b{};
    b.views[VIEW_oit_accumulation]=accumulation;b.views[VIEW_oit_weight]=weight;b.samplers[SMP_oit_sampler]=sampler_;
    sg_apply_bindings(&b);sg_draw(0,3,1);
}
void SceneRenderer::device_mpm(const physics::compute::Storage &points,
                               const physics::compute::Storage &previous,
                               const physics::compute::Storage &metadata, float interpolation) {
    const unsigned n = points.count() / 9;
    if (!n || points.count() % 9 || !mpm_device_pipeline_.id ||
        previous.count() != points.count() || metadata.count() != 1)
        return;
    mpm_display_params_t params{};
    std::copy(view_projection_.m.begin(), view_projection_.m.end(), params.view_projection);
    params.eye[0] = eye_.x;
    params.eye[1] = eye_.y;
    params.eye[2] = eye_.z;
    params.draw_settings[0] = std::clamp(interpolation, 0.f, 1.f);
    sg_apply_pipeline(mpm_device_pipeline_);
    sg_bindings b{};
    b.vertex_buffers[0] = meshes_[1];
    b.views[VIEW_mpm_display_points] = points.view();
    b.views[VIEW_mpm_display_previous] = previous.view();
    b.views[VIEW_mpm_display_metadata] = metadata.view();
    b.views[VIEW_mpm_material_texture] = texture_view_;
    b.samplers[SMP_mpm_material_sampler] = sampler_;
    sg_apply_bindings(&b);
    sg_apply_uniforms(UB_mpm_display_params, SG_RANGE(params));
    sg_draw(0, counts_[1], int(n));
}
bool SceneRenderer::setup_device_elastics(const std::vector<physics::SceneDeformable> &meshes) {
    clear_device_elastics();
    if (meshes.empty())
        return true;
    if (!elastic_device_pipeline_.id)
        return false;
    std::array<std::vector<physics::compute::Record>, 3> elements;
    unsigned first = 0, palette = 0;
    for (const auto &mesh : meshes) {
        const auto &d = mesh.description;
        const physics::DeformableDomain validation(d);
        for (unsigned i = 0; i < d.nodes.size(); ++i)
            elements[0].push_back({first + i, first + i, first + i, palette});
        for (auto e : d.edges)
            elements[1].push_back({first + e[0], first + e[1], 0, palette});
        for (auto f : d.surface)
            elements[2].push_back({first + f[0], first + f[1], first + f[2], palette});
        first += unsigned(d.nodes.size());
        ++palette;
    }
    std::vector<physics::compute::Record> topology;
    for (unsigned i = 0; i < elements.size(); ++i) {
        elastic_counts_[i] = unsigned(elements[i].size());
        topology.insert(topology.end(), elements[i].begin(), elements[i].end());
    }
    if (!elastic_visuals_.setup(unsigned(topology.size()), "physics-state-elastic-visual-topology",
                                topology.data())) {
        clear_device_elastics();
        return false;
    }
    return true;
}
void SceneRenderer::clear_device_elastics() {
    elastic_visuals_.shutdown();
    elastic_counts_ = {};
}
void SceneRenderer::device_elastics(const physics::compute::Storage &nodes,
                                    const physics::compute::Storage &previous, float interpolation) {
    if (!elastic_visuals_.count() || nodes.count() != elastic_counts_[0] || previous.count() != nodes.count())
        return;
    elastic_display_params_t params{};
    std::copy(view_projection_.m.begin(), view_projection_.m.end(), params.view_projection);
    params.eye[0] = eye_.x;
    params.eye[1] = eye_.y;
    params.eye[2] = eye_.z;
    params.draw_settings[1] = std::clamp(interpolation, 0.f, 1.f);
    params.visual_settings[0] = .11f;
    params.visual_settings[1] = .06f;
    unsigned offset = 0;
    for (unsigned kind = 0; kind < 3; ++kind) {
        if (elastic_counts_[kind]) {
            const int mesh = kind == 1 ? 2 : 1;
            params.draw_settings[0] = float(kind);
            params.draw_settings[2] = float(offset);
            sg_apply_pipeline(elastic_device_pipeline_);
            sg_bindings b{};
            b.vertex_buffers[0] = meshes_[mesh];
            b.views[VIEW_elastic_display_nodes] = nodes.view();
            b.views[VIEW_elastic_display_previous] = previous.view();
            b.views[VIEW_elastic_display_topology] = elastic_visuals_.view();
            b.views[VIEW_elastic_material_texture] = texture_view_;
            b.samplers[SMP_elastic_material_sampler] = sampler_;
            sg_apply_bindings(&b);
            sg_apply_uniforms(UB_elastic_display_params, SG_RANGE(params));
            sg_draw(0, kind == 2 ? 3 : counts_[mesh], int(elastic_counts_[kind]));
        }
        offset += elastic_counts_[kind];
    }
}
void SceneRenderer::shutdown() {
    device_visuals_.shutdown();
    for(auto p:{mpm_oit_pipeline_,oit_resolve_pipeline_})if(p.id)sg_destroy_pipeline(p);
    for(auto s:{mpm_oit_shader_,oit_resolve_shader_})if(s.id)sg_destroy_shader(s);
    mpm_oit_pipeline_={};oit_resolve_pipeline_={};mpm_oit_shader_={};oit_resolve_shader_={};
    clear_device_mpm();
    if(mpm_surface_pipeline_.id)sg_destroy_pipeline(mpm_surface_pipeline_);
    if(mpm_surface_shader_.id)sg_destroy_shader(mpm_surface_shader_);
    clear_device_elastics();
    if (mpm_device_pipeline_.id)
        sg_destroy_pipeline(mpm_device_pipeline_);
    if (mpm_device_shader_.id)
        sg_destroy_shader(mpm_device_shader_);
    if (grain_device_pipeline_.id)
        sg_destroy_pipeline(grain_device_pipeline_);
    if (grain_device_shader_.id)
        sg_destroy_shader(grain_device_shader_);
    if (elastic_device_pipeline_.id)
        sg_destroy_pipeline(elastic_device_pipeline_);
    if (elastic_device_shader_.id)
        sg_destroy_shader(elastic_device_shader_);
    if (device_pipeline_.id)
        sg_destroy_pipeline(device_pipeline_);
    if (device_shader_.id)
        sg_destroy_shader(device_shader_);
    for (auto mesh : meshes_)
        if (mesh.id)
            sg_destroy_buffer(mesh);
    if (instances_.id)
        sg_destroy_buffer(instances_);
    if (texture_view_.id)
        sg_destroy_view(texture_view_);
    if (texture_.id)
        sg_destroy_image(texture_);
    if (sampler_.id)
        sg_destroy_sampler(sampler_);
    if (transparent_.id)
        sg_destroy_pipeline(transparent_);
    if (transparent_skin_.id)
        sg_destroy_pipeline(transparent_skin_);
    if (pipeline_.id)
        sg_destroy_pipeline(pipeline_);
    if (shader_.id)
        sg_destroy_shader(shader_);
    if (vertices_.id)
        sg_destroy_buffer(vertices_);
    vertices_={};meshes_={};counts_={};instances_={};texture_={};texture_view_={};sampler_={};
    shader_={};device_shader_={};device_pipeline_={};mpm_device_shader_={};mpm_device_pipeline_={};
    mpm_surface_shader_={};mpm_surface_pipeline_={};grain_device_shader_={};grain_device_pipeline_={};
    elastic_device_shader_={};elastic_device_pipeline_={};pipeline_={};transparent_={};transparent_skin_={};
    draws_.clear();view_projection_={};eye_={};
}
} // namespace fidgets::engine
