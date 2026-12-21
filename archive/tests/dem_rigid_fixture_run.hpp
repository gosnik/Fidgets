#pragma once
bool dem_rigid_running = false;
DemRigidContacts df_solver;
fidgets::tests::DemRigidCase df_data;
Storage df_spheres, df_motion, df_rotation, df_gmaterials, df_gids, df_gfilters, df_gsettings, df_gmeta,
    df_poses, df_velocities, df_properties, df_shapes, df_bids, df_bfilters, df_bmaterials, df_bsettings,
    df_bmeta, df_nextids, df_nextfilters, df_lateg, df_lateb, df_eg, df_eb, df_ek, df_eh, df_ef, df_bt, df_gt;
std::array<Storage, 5> df_initial;
std::array<Storage, 3> df_before, df_probe;
sg_shader df_copy_shader{};
sg_pipeline df_copy_pipeline{};
DemGrainInput df_grains() {
    return {df_spheres, df_motion, df_rotation, df_gmaterials, df_gids, df_gfilters, df_gsettings, df_gmeta};
}
DemRigidInput df_bodies() {
    return {df_poses,    df_velocities, df_properties, df_shapes, df_bids,
            df_bfilters, df_bmaterials, df_bsettings,  df_bmeta};
}
void df_copy(const Storage &from, const Storage &to) {
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(df_copy_pipeline);
    sg_bindings b{};
    b.views[0] = from.view();
    b.views[1] = to.view();
    sg_apply_bindings(&b);
    sg_dispatch((from.count() + 127) / 128, 1, 1);
    sg_end_pass();
}
void cleanup_dem_rigid_fixture() {
    df_solver.shutdown();
    for (auto *s :
         {&df_spheres,     &df_motion,   &df_rotation,   &df_gmaterials, &df_gids,       &df_gfilters,
          &df_gsettings,   &df_gmeta,    &df_poses,      &df_velocities, &df_properties, &df_shapes,
          &df_bids,        &df_bfilters, &df_bmaterials, &df_bsettings,  &df_bmeta,      &df_nextids,
          &df_nextfilters, &df_lateg,    &df_lateb,      &df_eg,         &df_eb,         &df_ek,
          &df_eh,          &df_ef,       &df_bt,         &df_gt})
        s->shutdown();
    for (auto &s : df_initial)
        s.shutdown();
    for (auto &s : df_before)
        s.shutdown();
    for (auto &s : df_probe)
        s.shutdown();
    if (df_copy_pipeline.id)
        sg_destroy_pipeline(df_copy_pipeline);
    if (df_copy_shader.id)
        sg_destroy_shader(df_copy_shader);
    df_copy_pipeline = {};
    df_copy_shader = {};
}
void run_dem_rigid() {
    std::printf("DEM rigid fixture case %u op %u\n", test_case, operation);
    std::fflush(stdout);
    df_data = fidgets::tests::dem_rigid_case(test_case, operation);
    auto &f = df_data;
    capacity = f.config.grains;
    require(df_solver.setup(f.config), "DEM rigid setup");
    struct Input {
        Storage *storage;
        const std::vector<Record> *records;
        const char *name;
    };
    f.expected_keys.resize(3 * f.config.contacts);
    f.expected_history.resize(2 * f.config.contacts);
    f.expected_forces.resize(f.config.contacts);
    for (const auto &a : {Input{&df_spheres, &f.spheres, "spheres"},
                          {&df_motion, &f.motion, "motion"},
                          {&df_rotation, &f.rotation, "rotation"},
                          {&df_gmaterials, &f.grain_materials, "grain-materials"},
                          {&df_gids, &f.grain_ids, "grain-ids"},
                          {&df_gfilters, &f.grain_filters, "grain-filters"},
                          {&df_poses, &f.poses, "poses"},
                          {&df_velocities, &f.velocities, "velocities"},
                          {&df_properties, &f.properties, "properties"},
                          {&df_shapes, &f.shapes, "shapes"},
                          {&df_bids, &f.body_ids, "body-ids"},
                          {&df_bfilters, &f.body_filters, "body-filters"},
                          {&df_bmaterials, &f.body_materials, "body-materials"},
                          {&df_nextids, &f.next_ids, "next-ids"},
                          {&df_nextfilters, &f.next_filters, "next-filters"},
                          {&df_eg, &f.expected_grains, "expected-grains"},
                          {&df_eb, &f.expected_bodies, "expected-bodies"},
                          {&df_ek, &f.expected_keys, "expected-keys"},
                          {&df_eh, &f.expected_history, "expected-history"},
                          {&df_ef, &f.expected_forces, "expected-forces"},
                          {&df_bt, &f.body_torque_tolerance, "body-torque-tolerance"},
                          {&df_gt, &f.grain_force_tolerance, "grain-force-tolerance"}}) {
        auto label = std::string("physics-state-fixture-dem-rigid-") + a.name;
        require(a.storage->setup(a.records->size(), label.c_str(), a.records->data()),
                "DEM rigid input setup");
    }
    require(
        df_gsettings.setup(2, "physics-state-fixture-dem-rigid-grain-settings", f.grain_settings.data()) &&
            df_bsettings.setup(2, "physics-state-fixture-dem-rigid-body-settings", f.body_settings.data()) &&
            df_gmeta.setup(1, "physics-state-fixture-dem-rigid-grain-meta", &f.grain_meta) &&
            df_bmeta.setup(1, "physics-state-fixture-dem-rigid-body-meta", &f.body_meta),
        "DEM rigid settings/gates");
    Record glate = f.grain_meta, blate = f.body_meta;
    glate.z = blate.z = 8;
    require(df_lateg.setup(1, "physics-state-fixture-dem-rigid-late-grain", &glate) &&
                df_lateb.setup(1, "physics-state-fixture-dem-rigid-late-body", &blate),
            "DEM rigid late gates");
    const Storage *state[] = {&df_spheres, &df_motion, &df_rotation, &df_poses, &df_velocities};
    for (unsigned i = 0; i < 5; ++i) {
        auto label = "physics-state-fixture-dem-rigid-initial-" + std::to_string(i);
        require(df_initial[i].setup(state[i]->count(), label.c_str()), "DEM rigid state snapshot");
    }
    const Storage *history[] = {&df_solver.history(), &df_solver.history_keys(),
                                &df_solver.history_metadata()};
    for (unsigned i = 0; i < 3; ++i) {
        auto before = "physics-state-fixture-dem-rigid-before-" + std::to_string(i),
             probe = "physics-state-fixture-dem-rigid-probe-" + std::to_string(i);
        require(df_before[i].setup(history[i]->count(), before.c_str()) &&
                    df_probe[i].setup(history[i]->count(), probe.c_str()),
                "DEM rigid history snapshots");
    }
    df_copy_shader = sg_make_shader(world_surface_history_shader_desc(sg_query_backend()));
    require(sg_query_shader_state(df_copy_shader) == SG_RESOURCESTATE_VALID, "DEM rigid copy shader");
    sg_pipeline_desc p{};
    p.compute = true;
    p.shader = df_copy_shader;
    p.label = "dem-rigid-fixture-copy";
    df_copy_pipeline = sg_make_pipeline(&p);
    require(sg_query_pipeline_state(df_copy_pipeline) == SG_RESOURCESTATE_VALID, "DEM rigid copy pipeline");
    bool rejected = false;
    try {
        df_solver.commit(df_gmeta, df_bmeta);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "DEM rigid commit before prepare");
#if defined(__EMSCRIPTEN__)
    EM_ASM({
        if (window.__computeAudit)
            window.__computeAudit.begin();
    });
#endif
    for (unsigned i = 0; i < 5; ++i)
        df_copy(*state[i], df_initial[i]);
    if (f.seed) {
        df_solver.prepare(df_grains(), df_bodies());
        df_solver.commit(df_gmeta, df_bmeta);
    }
    if (test_case == 32)
        df_copy(df_nextids, df_gids);
    if (test_case == 33)
        df_copy(df_nextids, df_bids);
    if (test_case == 34)
        df_copy(df_nextfilters, df_gfilters);
    for (unsigned step = 0; step < f.steps; ++step) {
        bool last = step + 1 == f.steps;
        if (last)
            for (unsigned i = 0; i < 3; ++i)
                df_copy(*history[i], df_before[i]);
        df_solver.prepare(df_grains(), df_bodies());
        if (test_case == 31)
            df_solver.prepare(df_grains(), df_bodies());
        if (last)
            for (unsigned i = 0; i < 3; ++i)
                df_copy(*history[i], df_probe[i]);
        if (test_case == 29)
            df_copy(df_lateb, df_bmeta);
        if (test_case == 30)
            df_copy(df_lateg, df_gmeta);
        df_solver.merge_errors(df_gmeta, df_bmeta);
        df_solver.commit(df_gmeta, df_bmeta);
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_dem_rigid() {
    const auto &f = df_data;
    auto gm = read(df_gmeta)[0], bm = read(df_bmeta)[0], hm = read(df_solver.history_metadata())[0];
    if (gm.z != f.error || bm.z != f.error)
        std::fprintf(stderr, "DEM rigid gates %u/%u expected %u\n", gm.z, bm.z, f.error);
    require(gm.z == f.error && bm.z == f.error, "DEM rigid shared errors");
    require(gm.x == f.grain_meta.x && bm.x == f.body_meta.x && gm.y == (f.error ? 0 : gm.x) &&
                bm.y == (f.error ? 0 : bm.x) && gm.w == f.grain_meta.w && bm.w == f.body_meta.w,
            "DEM rigid preserved metadata");
    const auto exact = [](const Storage &a, const Storage &b) {
        auto x = read(a), y = read(b);
        return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(Record)) == 0;
    };
    const Storage *state[] = {&df_spheres, &df_motion, &df_rotation, &df_poses, &df_velocities};
    for (unsigned i = 0; i < 5; ++i)
        require(exact(*state[i], df_initial[i]), "DEM rigid leaves all motion state unchanged");
    const Storage *history[] = {&df_solver.history(), &df_solver.history_keys(),
                                &df_solver.history_metadata()};
    for (unsigned i = 0; i < 3; ++i) {
        require(exact(df_before[i], df_probe[i]), "DEM rigid prepare does not publish history");
        if (f.error)
            require(exact(*history[i], df_before[i]), "DEM rigid rejection preserves history bits");
    }
    const auto compare = [](const Record &a, const Record &b, float absolute, float relative,
                            const char *why) {
        auto x = fidgets::tests::unpack(a), y = fidgets::tests::unpack(b);
        for (unsigned k = 0; k < 4; ++k) {
            if (!std::isfinite(x[k]) || std::abs(x[k] - y[k]) > absolute + relative * std::abs(y[k]))
                std::fprintf(stderr, "%s component %u %.9g vs %.9g\n", why, k, x[k], y[k]);
            require(std::isfinite(x[k]) && std::abs(x[k] - y[k]) <= absolute + relative * std::abs(y[k]),
                    why);
        }
    };
    if (!f.error) {
        auto ga = read(df_solver.grain_accumulated()), ba = read(df_solver.body_accumulated());
        for (unsigned i = 0; i < ga.size(); ++i) {
            auto tolerance = fidgets::tests::unpack(f.grain_force_tolerance[i / 3]);
            float absolute = i % 3 == 0 ? std::max({.003f, tolerance[0], tolerance[1], tolerance[2]}) : .003f;
            compare(ga[i], f.expected_grains[i], absolute, 1e-4f, "DEM CPU grain force/torque/stability");
        }
        for (unsigned i = 0; i < ba.size(); ++i) {
            auto tolerance = fidgets::tests::unpack(f.body_torque_tolerance[i / 3]);
            float absolute = i % 3 == 1 ? std::max({.003f, tolerance[0], tolerance[1], tolerance[2]}) : .003f;
            compare(ba[i], f.expected_bodies[i], absolute, 1e-4f, "DEM CPU body force/torque/stability");
        }
        std::array<double, 6> sum{}, scale{};
        const auto moment = [&](const std::vector<Record> &values, unsigned count, bool bodies) {
            const float dt = fidgets::tests::unpack(f.grain_settings[0])[0];
            for (unsigned i = 0; i < count; ++i) {
                auto p = fidgets::tests::unpack(bodies ? f.poses[i] : f.spheres[i]);
                auto force = fidgets::tests::unpack(values[3 * i]),
                     torque = fidgets::tests::unpack(values[3 * i + 1]);
                if (force[0] == 0 && force[1] == 0 && force[2] == 0 && torque[0] == 0 && torque[1] == 0 &&
                    torque[2] == 0)
                    continue;
                if (bodies && f.velocities[i].w == 2) {
                    auto v = fidgets::tests::unpack(f.velocities[i]);
                    for (unsigned k = 0; k < 3; ++k)
                        p[k] += v[k] * dt;
                }
                for (unsigned k = 0; k < 3; ++k) {
                    unsigned j = (k + 1) % 3, l = (k + 2) % 3;
                    double orbital = double(p[j]) * force[l] - double(p[l]) * force[j];
                    sum[k] += force[k];
                    sum[k + 3] += torque[k] + orbital;
                    scale[k] += std::abs(force[k]);
                    scale[k + 3] += std::abs(torque[k]) + std::abs(double(p[j]) * force[l]) +
                                    std::abs(double(p[l]) * force[j]);
                }
            }
        };
        moment(ga, f.config.grains, false);
        moment(ba, f.config.bodies, true);
        for (unsigned k = 0; k < 6; ++k)
            require(std::abs(sum[k]) <= 5e-5 * (1 + scale[k]),
                    "DEM rigid balanced force/world-origin torque");
        require(hm.x == f.contacts, "DEM rigid CPU contact count");
    }
    if (!f.error || f.seed) {
        auto keys = read(df_solver.history_keys()), h = read(df_solver.history()),
             forces = read(df_solver.contact_forces());
        require(hm.x == f.contacts, "DEM rigid accepted history count");
        for (unsigned i = 0; i < hm.x; ++i) {
            unsigned j = 0;
            for (; j < f.contacts; ++j)
                if (std::memcmp(&keys[3 * i], &f.expected_keys[3 * j], 3 * sizeof(Record)) == 0)
                    break;
            require(j < f.contacts, "DEM rigid full generation/feature key");
            if (!f.error)
                compare(forces[i], f.expected_forces[j], .006f, 1e-4f, "DEM rigid per-contact force");
            require(h[2 * i].w == f.expected_history[2 * j].w, "DEM rigid active history");
            auto actual = h[2 * i], expected = f.expected_history[2 * j];
            actual.w = expected.w = 0;
            compare(actual, expected, 1e-5f, 1e-5f, "DEM rigid history normal");
            compare(h[2 * i + 1], f.expected_history[2 * j + 1], 1e-6f, 2e-4f,
                    "DEM rigid history displacement");
        }
    }
    std::printf("dem-rigid case=%u operation=%u grains=%u bodies=%u contacts=%u error=%u bytes=%llu passed\n",
                test_case, operation, f.config.grains, f.config.bodies, hm.x, gm.z,
                (unsigned long long)df_solver.resident_bytes());
}
#endif
