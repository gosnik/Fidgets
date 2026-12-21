#pragma once
SurfaceDemStep sn_step;
bool sn_step_enabled = false;
Storage sn_step_meta;
std::array<Storage, 3> sn_step_before, sn_step_probe, sn_step_after, sn_step_loads;
sg_shader sn_step_copy_shader{}, sn_step_fault_shader{};
sg_pipeline sn_step_copy_pipeline{}, sn_step_fault_pipeline{};
void surface_step_copy(const Storage &, const Storage &);
#include "grain_surface_packing_fixture.hpp"
void cleanup_surface_step_fixture() {
    cleanup_grain_surface_packing_fixture();
    sn_step.shutdown();
    sn_step_meta.shutdown();
    for (auto *group : {&sn_step_before, &sn_step_probe, &sn_step_after, &sn_step_loads})
        for (auto &s : *group)
            s.shutdown();
    for (auto *p : {&sn_step_copy_pipeline, &sn_step_fault_pipeline}) {
        if (p->id)
            sg_destroy_pipeline(*p);
        *p = {};
    }
    for (auto *s : {&sn_step_copy_shader, &sn_step_fault_shader}) {
        if (s->id)
            sg_destroy_shader(*s);
        *s = {};
    }
    sn_step_enabled = false;
}
void setup_surface_step_fixture(const fidgets::tests::SurfaceNarrowCase &f) {
    sn_step_enabled = f.dem_case >= 56 && f.dem_case < 74 && !f.dem_error && !f.key_error;
    if (!sn_step_enabled)
        return;
    setup_grain_surface_packing_fixture();
    std::vector<unsigned> grains, nodes;
    for (unsigned i = f.config.sample_capacity; i-- > 0;)
        (i % 4 == 0 ? grains : nodes).push_back(i);
    grains.push_back(UINT32_MAX);
    nodes.push_back(UINT32_MAX);
    require(sn_step.setup({f.config.sample_capacity, f.config.proxy_capacity, f.config.contact_capacity},
                          grains, nodes),
            "Surface DEM transaction setup");
    require(sn_step_meta.setup(1, "physics-state-fixture-surface-step-meta"), "Surface step metadata");
    const unsigned sizes[] = {2 * f.config.contact_capacity, 3 * f.config.contact_capacity, 1};
    for (unsigned i = 0; i < 3; ++i) {
        for (auto pair : {std::make_pair(&sn_step_before, "before"), std::make_pair(&sn_step_probe, "probe"),
                          std::make_pair(&sn_step_after, "after")}) {
            const auto name =
                std::string("physics-state-fixture-surface-step-") + pair.second + "-" + std::to_string(i);
            require((*pair.first)[i].setup(sizes[i], name.c_str()), "Surface step frozen history");
        }
        const auto name = "physics-state-fixture-surface-step-load-" + std::to_string(i);
        require(sn_step_loads[i].setup(i == 0 ? 3 * grains.size() : nodes.size(), name.c_str()),
                "Surface step load snapshot");
    }
    sn_step_copy_shader = sg_make_shader(coupled_surface_capture_shader_desc(sg_query_backend()));
    sn_step_fault_shader = sg_make_shader(coupled_late_fault_shader_desc(sg_query_backend()));
    require(sg_query_shader_state(sn_step_copy_shader) == SG_RESOURCESTATE_VALID &&
                sg_query_shader_state(sn_step_fault_shader) == SG_RESOURCESTATE_VALID,
            "Surface step fixture shaders");
    sg_pipeline_desc p{};
    p.compute = true;
    p.shader = sn_step_copy_shader;
    sn_step_copy_pipeline = sg_make_pipeline(&p);
    p.shader = sn_step_fault_shader;
    sn_step_fault_pipeline = sg_make_pipeline(&p);
    require(sg_query_pipeline_state(sn_step_copy_pipeline) == SG_RESOURCESTATE_VALID &&
                sg_query_pipeline_state(sn_step_fault_pipeline) == SG_RESOURCESTATE_VALID,
            "Surface step fixture pipelines");
}
void surface_step_copy(const Storage &from, const Storage &to) {
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(sn_step_copy_pipeline);
    sg_bindings b{};
    b.views[0] = from.view();
    b.views[1] = to.view();
    sg_apply_bindings(&b);
    sg_dispatch((from.count() + 127) / 128, 1, 1);
    sg_end_pass();
}
void run_surface_step_fixture() {
    if (!sn_step_enabled)
        return;
    run_grain_surface_packing_fixture();
    surface_step_copy(sn_meta, sn_step_meta);
    const SurfaceDemStepInput v{*sn_contacts,     sn_state,        sn_velocities,
                                sn_grain_motion,  sn_identities,   sn_node_identities,
                                sn_dem_materials, sn_dem_settings, sn_step_meta};
    bool rejected = false;
    try {
        sn_step.commit(v);
    } catch (const std::logic_error &) {
        rejected = true;
    }
    require(rejected, "Surface step unprepared commit");
    for (const Storage *invalid_settings :
         std::array<const Storage *, 2>{&sn_step_meta, &sn_step.history().history_metadata()}) {
        const SurfaceDemStepInput bad{v.contacts,     v.current,          v.sample_motion,
                                      v.grain_motion, v.proxy_identities, v.node_identities,
                                      v.materials,    *invalid_settings,  v.metadata};
        rejected = false;
        try {
            sn_step.prepare(bad);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "Surface step rejects input/workspace aliases before preparing");
    }
    for (unsigned i = 0; i <= operation; ++i) {
        sn_step.prepare(v);
        rejected = false;
        try {
            sn_step.prepare(v);
        } catch (const std::logic_error &) {
            rejected = true;
        }
        require(rejected, "Surface step pending proposal cannot be replaced");
        const SurfaceDemStepInput wrong_gate{v.contacts,     v.current,          v.sample_motion,
                                             v.grain_motion, v.proxy_identities, v.node_identities,
                                             v.materials,    v.settings,         sn_meta};
        rejected = false;
        try {
            sn_step.commit(wrong_gate);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "Surface step requires its prepared gate allocation");
        sn_step.commit(v);
    }
    const Storage *loads[] = {&sn_step.loads().grain_loads(), &sn_step.loads().elastic_forces(),
                              &sn_step.loads().elastic_stability()};
    const Storage *history[] = {&sn_step.history().history(), &sn_step.history().history_keys(),
                                &sn_step.history().history_metadata()};
    for (unsigned i = 0; i < 3; ++i) {
        surface_step_copy(*loads[i], sn_step_loads[i]);
        surface_step_copy(*history[i], sn_step_before[i]);
    }
    sn_step.prepare(v);
    for (unsigned i = 0; i < 3; ++i)
        surface_step_copy(*history[i], sn_step_probe[i]);
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(sn_step_fault_pipeline);
    sg_bindings b{};
    b.views[0] = sn_step_meta.view();
    sg_apply_bindings(&b);
    sg_dispatch(1, 1, 1);
    sg_end_pass();
    sn_step.validate_finish(v);
    sn_step.commit(v);
    for (unsigned i = 0; i < 3; ++i)
        surface_step_copy(*history[i], sn_step_after[i]);
    rejected = false;
    try {
        sn_step.commit(v);
    } catch (const std::logic_error &) {
        rejected = true;
    }
    require(rejected, "Surface step cannot commit twice");
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_surface_step_fixture() {
    if (!sn_step_enabled)
        return;
    check_grain_surface_packing_fixture();
    auto exact = [](const Storage &a, const Storage &b, const char *why) {
        const auto x = read(a), y = read(b);
        require(x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(Record)) == 0, why);
    };
    require(read(sn_step_meta)[0].z == 8, "Surface step external error joins acceptance gate");
    if (test_case == 56) {
        const auto accepted = read(sn_step_before[0]);
        bool friction = false;
        for (unsigned i = 1; i < accepted.size(); i += 2)
            friction |= ((accepted[i].x | accepted[i].y | accepted[i].z) & 0x7fffffffu) != 0;
        require(friction, "Surface step rollback retains nonzero tangential history");
    }
    const Storage *loads[] = {&surface_loads.grain_loads(), &surface_loads.elastic_forces(),
                              &surface_loads.elastic_stability()};
    const Storage *history[] = {&surface_history.history(), &surface_history.history_keys(),
                                &surface_history.history_metadata()};
    for (unsigned i = 0; i < 3; ++i) {
        exact(sn_step_before[i], sn_step_probe[i], "Surface step prepare preserves history");
        exact(sn_step_before[i], sn_step_after[i], "Surface step late error preserves history");
        exact(sn_step_before[i], *history[i], "Surface step matches independently scheduled history");
        exact(sn_step_loads[i], *loads[i], "Surface step matches independently scheduled loads");
    }
    std::printf("surface transaction case=%u operation=%u loads/history/rollback passed\n", test_case,
                operation);
}
#endif
