#include "elastic_gpu.hpp"
#include "../shaders/elastic.glsl.h"
#include <algorithm>
#include <set>
#include <stdexcept>

namespace fidgets {
bool GpuElastic::setup(const ElasticToy &toy) {
#if defined(FIDGETS_DISABLE_GPU_XPBD)
    (void)toy;
    return false;
#endif
    if (!sg_query_features().compute)
        return false;
    const auto backend = sg_query_backend();
    shaders_[0] = sg_make_shader(elastic_step_shader_desc(backend));
    shaders_[1] = sg_make_shader(elastic_render_shader_desc(backend));
    sg_pipeline_desc p{};
    p.shader = shaders_[0];
    p.compute = true;
    p.label = "elastic-xpbd-step";
    pipelines_[0] = sg_make_pipeline(&p);
    p = {};
    p.shader = shaders_[1];
    p.label = "elastic-xpbd-render";
    p.layout.buffers[0].stride = 32;
    p.layout.attrs[ATTR_elastic_render_position].format = SG_VERTEXFORMAT_FLOAT3;
    p.layout.attrs[ATTR_elastic_render_normal].format = SG_VERTEXFORMAT_FLOAT3;
    p.sample_count = 1;
    p.colors[0].pixel_format = SG_PIXELFORMAT_RGBA8;
    p.depth.pixel_format = SG_PIXELFORMAT_DEPTH;
    p.depth.compare = SG_COMPAREFUNC_LESS_EQUAL;
    p.depth.write_enabled = true;
    p.cull_mode = SG_CULLMODE_BACK;
    p.face_winding = SG_FACEWINDING_CCW;
    pipelines_[1] = sg_make_pipeline(&p);
    ready_ = sg_query_pipeline_state(pipelines_[0]) == SG_RESOURCESTATE_VALID &&
             sg_query_pipeline_state(pipelines_[1]) == SG_RESOURCESTATE_VALID;
    if (ready_)
        reset(toy);
    else
        shutdown();
    return ready_;
}
void GpuElastic::reset(const ElasticToy &toy) {
    if (!ready_ || toy.press)
        return;
    if (toy.nodes.empty() || toy.nodes.size() > 128 || toy.edges.empty() || toy.edges.size() > 1024 ||
        toy.tets.empty() || toy.tets.size() > 512)
        throw std::invalid_argument("Elastic GPU lattice exceeds its configured workspace");
    held = pick = false;
    kick = 0;
    for (int i = 0; i < 3; ++i) {
        if (views_[i].id)
            sg_destroy_view(views_[i]);
        if (buffers_[i].id)
            sg_destroy_buffer(buffers_[i]);
    }
    struct Node {
        float pos[4], prev[4], vel[4];
    };
    struct Edge {
        float data[4];
    };
    struct Tet {
        float ids[4], data[4];
    };
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<Tet> tets;
    for (auto &p : toy.nodes)
        nodes.push_back(
            {{p.position.x, p.position.y, p.position.z, p.inverse_mass}, {0, 0, 0, 0}, {0, 0, 0, -1}});
    // Greedy graph coloring guarantees disjoint writes in every shared-memory phase.
    std::vector<std::set<int>> used;
    const auto color = [&](std::vector<int> ids) {
        int c = 0;
        for (; c < int(used.size()); ++c) {
            bool conflict = false;
            for (int id : ids)
                conflict |= used[c].count(id) > 0;
            if (!conflict)
                break;
        }
        if (c == int(used.size()))
            used.emplace_back();
        for (int id : ids)
            used[c].insert(id);
        return c;
    };
    for (auto &e : toy.edges)
        edges.push_back({{float(e.a), float(e.b), float(color({e.a, e.b})), e.rest}});
    edge_colors_ = int(used.size());
    used.clear();
    for (auto &t : toy.tets)
        tets.push_back({{float(t.nodes[0]), float(t.nodes[1]), float(t.nodes[2]), float(t.nodes[3])},
                        {t.rest, float(color({t.nodes.begin(), t.nodes.end()})), 0, 0}});
    tet_colors_ = int(used.size());
    node_count_ = int(nodes.size());
    edge_count_ = int(edges.size());
    tet_count_ = int(tets.size());
    const sg_range data[] = {{nodes.data(), nodes.size() * sizeof(Node)},
                             {edges.data(), edges.size() * sizeof(Edge)},
                             {tets.data(), tets.size() * sizeof(Tet)}};
    const char *labels[] = {"elastic-xpbd-nodes", "elastic-xpbd-edges", "elastic-xpbd-tets"};
    for (int i = 0; i < 3; ++i) {
        sg_buffer_desc b{};
        b.usage.storage_buffer = true;
        b.data = data[i];
        b.label = labels[i];
        buffers_[i] = sg_make_buffer(&b);
        sg_view_desc v{};
        v.storage_buffer.buffer = buffers_[i];
        views_[i] = sg_make_view(&v);
    }
}
void GpuElastic::step() {
    if (!ready_)
        return;
    elastic_step_params_t p{{float(edge_count_), float(tet_count_), float(edge_colors_), float(tet_colors_)},
                            {origin.x, origin.y, origin.z, 0},
                            {direction.x, direction.y, direction.z, 0},
                            {held ? 1.0f : 0.0f, pick ? 1.0f : 0.0f, kick, 0}};
    sg_pass pass{};
    pass.compute = true;
    sg_begin_pass(&pass);
    sg_apply_pipeline(pipelines_[0]);
    sg_bindings bindings{};
    bindings.views[VIEW_elastic_nodes] = views_[0];
    bindings.views[VIEW_elastic_edges] = views_[1];
    bindings.views[VIEW_elastic_tets] = views_[2];
    sg_apply_bindings(&bindings);
    sg_apply_uniforms(UB_elastic_step_params, SG_RANGE(p));
    sg_dispatch(1, 1, 1);
    sg_end_pass();
    pick = false;
    kick = 0;
}
void GpuElastic::draw(const engine::OrbitCamera &camera, float aspect,
                      const engine::SceneRenderer &renderer) {
    if (!ready_)
        return;
    const auto backend = sg_query_backend();
    auto vp = camera.view_projection(aspect, backend == SG_BACKEND_GLCORE || backend == SG_BACKEND_GLES3);
    auto eye = camera.eye();
    elastic_render_params_t p{};
    std::copy(vp.m.begin(), vp.m.end(), p.view_projection);
    p.eye[0] = eye.x;
    p.eye[1] = eye.y;
    p.eye[2] = eye.z;
    sg_apply_pipeline(pipelines_[1]);
    for (int mode = 0; mode < 2; ++mode) {
        int mesh = mode == 0 ? 2 : 1;
        sg_bindings bindings{};
        bindings.vertex_buffers[0] = renderer.component_mesh(mesh);
        bindings.views[VIEW_elastic_render_nodes] = views_[0];
        bindings.views[VIEW_elastic_render_edges] = views_[1];
        p.options[0] = float(mode);
        sg_apply_bindings(&bindings);
        sg_apply_uniforms(UB_elastic_render_params, SG_RANGE(p));
        sg_draw(0, renderer.component_count(mesh), mode == 0 ? edge_count_ : node_count_);
    }
}
void GpuElastic::shutdown() {
    for (auto v : views_)
        if (v.id)
            sg_destroy_view(v);
    for (auto b : buffers_)
        if (b.id)
            sg_destroy_buffer(b);
    for (auto p : pipelines_)
        if (p.id)
            sg_destroy_pipeline(p);
    for (auto s : shaders_)
        if (s.id)
            sg_destroy_shader(s);
    *this = {};
}
} // namespace fidgets
