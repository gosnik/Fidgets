#pragma once
bool dem_grain_running = false, dem_grain_submitting = false;
unsigned dg_submitted = 0;
DemGrainStep dg_solver;
fidgets::tests::DemGrainCase dg_data;
Storage dg_spheres, dg_motion, dg_rotation, dg_materials, dg_ids, dg_filters, dg_settings, dg_meta, dg_late,
    dg_reset, dg_external, dg_external_reset, dg_external_variant, dg_targets;
Storage dg_before_spheres, dg_before_motion, dg_before_rotation, dg_before_history, dg_before_keys,
    dg_before_hmeta, dg_probe_spheres, dg_probe_motion, dg_probe_rotation, dg_probe_history;
sg_shader dg_copy_shader{};
sg_pipeline dg_copy_pipeline{};
DemGrainInput dg_input() {
    return {dg_spheres, dg_motion, dg_rotation, dg_materials, dg_ids, dg_filters, dg_settings, dg_meta};
}
void dg_copy(const Storage &from, const Storage &to) {
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(dg_copy_pipeline);
    sg_bindings b{};
    b.views[0] = from.view();
    b.views[1] = to.view();
    sg_apply_bindings(&b);
    sg_dispatch((from.count() + 127) / 128, 1, 1);
    sg_end_pass();
}
void cleanup_dem_grain_fixture() {
    dg_solver.shutdown();
    for (auto *s : {&dg_spheres,
                    &dg_motion,
                    &dg_rotation,
                    &dg_materials,
                    &dg_ids,
                    &dg_filters,
                    &dg_settings,
                    &dg_meta,
                    &dg_late,
                    &dg_reset,
                    &dg_external,
                    &dg_external_reset,
                    &dg_external_variant,
                    &dg_targets,
                    &dg_before_spheres,
                    &dg_before_motion,
                    &dg_before_rotation,
                    &dg_before_history,
                    &dg_before_keys,
                    &dg_before_hmeta,
                    &dg_probe_spheres,
                    &dg_probe_motion,
                    &dg_probe_rotation,
                    &dg_probe_history})
        s->shutdown();
    if (dg_copy_pipeline.id)
        sg_destroy_pipeline(dg_copy_pipeline);
    if (dg_copy_shader.id)
        sg_destroy_shader(dg_copy_shader);
    dg_copy_pipeline = {};
    dg_copy_shader = {};
    dem_grain_submitting = false;
}
void submit_dem_grain();
void run_dem_grain() {
    std::printf("DEM grain fixture case %u op %u\n", test_case, operation);
    std::fflush(stdout);
    dg_data = fidgets::tests::dem_grain_case(test_case, operation);
    const auto &f = dg_data;
    capacity = f.config.grain_capacity;
    require(dg_solver.setup(f.config), "DEM grain step setup");
    require(dg_spheres.setup(capacity, "physics-state-fixture-dem-grains-spheres", f.spheres.data()),
            "DEM grain spheres");
    require(dg_motion.setup(2 * capacity, "physics-state-fixture-dem-grains-motion", f.motion.data()),
            "DEM grain motion");
    require(dg_rotation.setup(capacity, "physics-state-fixture-dem-grains-rotation", f.rotation.data()),
            "DEM grain rotation");
    require(
        dg_materials.setup(2 * capacity, "physics-state-fixture-dem-grains-materials", f.materials.data()),
        "DEM grain materials");
    require(dg_ids.setup(capacity, "physics-state-fixture-dem-grains-ids", f.identities.data()),
            "DEM grain IDs");
    require(dg_filters.setup(capacity, "physics-state-fixture-dem-grains-filters", f.filters.data()),
            "DEM grain filters");
    require(dg_settings.setup(2, "physics-state-fixture-dem-grains-settings", f.settings.data()),
            "DEM grain settings");
    require(dg_meta.setup(1, "physics-state-fixture-dem-grains-meta", &f.metadata), "DEM grain metadata");
    const Record late{f.count, 0, 8, 0xabcd};
    require(dg_late.setup(1, "physics-state-fixture-dem-grains-late", &late) &&
                dg_reset.setup(1, "physics-state-fixture-dem-grains-reset", &f.metadata),
            "DEM grain gates");
    require(dg_before_spheres.setup(capacity, "physics-state-fixture-dem-grains-before-spheres") &&
                dg_before_motion.setup(2 * capacity, "physics-state-fixture-dem-grains-before-motion") &&
                dg_before_rotation.setup(capacity, "physics-state-fixture-dem-grains-before-rotation") &&
                dg_before_history.setup(2 * f.config.contact_capacity,
                                        "physics-state-fixture-dem-grains-before-history") &&
                dg_before_keys.setup(3 * f.config.contact_capacity,
                                     "physics-state-fixture-dem-grains-before-keys") &&
                dg_before_hmeta.setup(1, "physics-state-fixture-dem-grains-before-hmeta"),
            "DEM grain snapshots");
    require(dg_probe_spheres.setup(capacity, "physics-state-fixture-dem-grains-probe-spheres") &&
                dg_probe_motion.setup(2 * capacity, "physics-state-fixture-dem-grains-probe-motion") &&
                dg_probe_rotation.setup(capacity, "physics-state-fixture-dem-grains-probe-rotation") &&
                dg_probe_history.setup(2 * f.config.contact_capacity,
                                       "physics-state-fixture-dem-grains-probe-history"),
            "DEM grain prepare snapshots");
    if (!dg_copy_shader.id) {
        dg_copy_shader = sg_make_shader(world_surface_history_shader_desc(sg_query_backend()));
        require(sg_query_shader_state(dg_copy_shader) == SG_RESOURCESTATE_VALID, "DEM grain copy shader");
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = dg_copy_shader;
        p.label = "dem-grain-fixture-copy";
        dg_copy_pipeline = sg_make_pipeline(&p);
        require(sg_query_pipeline_state(dg_copy_pipeline) == SG_RESOURCESTATE_VALID,
                "DEM grain copy pipeline");
    }
    if (f.external) {
        require(dg_external.setup(3 * capacity, "physics-state-fixture-dem-grains-external",
                                  f.external_values.data()) &&
                    dg_external_reset.setup(3 * capacity, "physics-state-fixture-dem-grains-external-reset",
                                            f.external_values.data()) &&
                    dg_external_variant.setup(3 * capacity,
                                              "physics-state-fixture-dem-grains-external-variant",
                                              f.external_variant.data()),
                "DEM external contributions");
    }
    if (!f.targets.empty())
        require(dg_targets.setup(3 * capacity, "physics-state-fixture-dem-grains-targets", f.targets.data()),
                "DEM grain targets");
    for (const auto *invalid : {static_cast<const Storage *>(&dg_motion), &dg_solver.accumulated()}) {
        bool rejected = false;
        try {
            dg_solver.prepare(dg_input(), invalid);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "DEM external allocation size/workspace alias rejected");
        rejected = false;
        try {
            dg_solver.prepare(dg_input(), nullptr, invalid);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "DEM target allocation size/workspace alias rejected");
    }
    if (!f.targets.empty()) {
        bool rejected = false;
        try {
            dg_solver.prepare(dg_input(), &dg_targets, &dg_targets);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "DEM targets must not alias external loads");
    }
    bool threw = false;
    try {
        dg_solver.commit(dg_input());
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    require(threw, "DEM grain commit before prepare rejected");
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeDemGrainExpected = ({
                spheres : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $6 * 4)),
                motion : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + $6 * 8)),
                rotation : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $6 * 4)),
                initialSpheres : Array.from(HEAPU32.subarray($3 >>> 2, ($3 >>> 2) + $6 * 4)),
                initialMotion : Array.from(HEAPU32.subarray($4 >>> 2, ($4 >>> 2) + $6 * 8)),
                ids : Array.from(HEAPU32.subarray($5 >>> 2, ($5 >>> 2) + $6 * 4))
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        f.expected_spheres.data(), f.expected_motion.data(), f.expected_rotation.data(), f.spheres.data(),
        f.motion.data(), f.identities.data(), capacity);
#endif
    if (f.seed) {
        dg_solver.prepare(dg_input(), f.external ? &dg_external : nullptr,
                          f.targets.empty() ? nullptr : &dg_targets);
        dg_solver.commit(dg_input());
    }
    dg_submitted = 0;
    dem_grain_submitting = true;
    submit_dem_grain();
}
void submit_dem_grain() {
    const auto &f = dg_data;
    const auto end = std::min(f.steps, dg_submitted + 8u);
    for (; dg_submitted < end; ++dg_submitted) {
        bool last = dg_submitted + 1 == f.steps;
        if (last) {
            dg_copy(dg_spheres, dg_before_spheres);
            dg_copy(dg_motion, dg_before_motion);
            dg_copy(dg_rotation, dg_before_rotation);
            dg_copy(dg_solver.history(), dg_before_history);
            dg_copy(dg_solver.history_keys(), dg_before_keys);
            dg_copy(dg_solver.history_metadata(), dg_before_hmeta);
        }
        if (test_case == 49 || test_case == 50)
            dg_copy(dg_external_variant, dg_external);
        dg_solver.prepare(dg_input(), f.external ? &dg_external : nullptr,
                          f.targets.empty() ? nullptr : &dg_targets);
        if (test_case == 49) {
            dg_copy(dg_external_reset, dg_external);
            dg_solver.prepare(dg_input(), &dg_external);
        }
        if (test_case == 29 || test_case == 62)
            dg_solver.prepare(dg_input(), f.external ? &dg_external : nullptr,
                              f.targets.empty() ? nullptr : &dg_targets);
        if (last) {
            dg_copy(dg_spheres, dg_probe_spheres);
            dg_copy(dg_motion, dg_probe_motion);
            dg_copy(dg_rotation, dg_probe_rotation);
            dg_copy(dg_solver.history(), dg_probe_history);
        }
        if (test_case == 27 || test_case == 28 || test_case == 48 || test_case == 61)
            dg_copy(dg_late, dg_meta);
        if (test_case == 52)
            dg_copy(dg_external_variant, dg_external);
        dg_solver.commit(dg_input());
        if (test_case == 52)
            dg_copy(dg_external_reset, dg_external);
        if (test_case == 28 || test_case == 50) {
            dg_copy(dg_reset, dg_meta);
            if (test_case == 50)
                dg_copy(dg_external_reset, dg_external);
            dg_solver.prepare(dg_input(), f.external ? &dg_external : nullptr,
                              f.targets.empty() ? nullptr : &dg_targets);
            dg_solver.commit(dg_input());
        }
    }
    dem_grain_submitting = dg_submitted < f.steps;
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_dem_grain() {
    const auto &f = dg_data;
    const auto meta = read(dg_meta)[0], hm = read(dg_solver.history_metadata())[0];
    if (meta.z != f.error)
        std::fprintf(stderr, "DEM grain error %u expected %u case %u op %u\n", meta.z, f.error, test_case,
                     operation);
    require(meta.z == f.error, "DEM grain common acceptance");
    require(meta.x == f.count && meta.y == (f.error ? 0 : f.count) && meta.w == 0xabcd,
            "DEM grain common metadata");
    const auto exact = [](const Storage &a, const Storage &b) {
        auto x = read(a), y = read(b);
        return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(Record)) == 0;
    };
    require(exact(dg_before_spheres, dg_probe_spheres) && exact(dg_before_motion, dg_probe_motion) &&
                exact(dg_before_rotation, dg_probe_rotation) && exact(dg_before_history, dg_probe_history),
            "DEM prepare leaves authoritative state/history unchanged");
    if (f.error)
        require(exact(dg_before_spheres, dg_spheres) && exact(dg_before_motion, dg_motion) &&
                    exact(dg_before_rotation, dg_rotation) && exact(dg_before_history, dg_solver.history()) &&
                    exact(dg_before_keys, dg_solver.history_keys()) &&
                    exact(dg_before_hmeta, dg_solver.history_metadata()),
                "DEM rejected interval preserves all state/history bits");
    const auto compare = [&](const std::vector<Record> &actual, const std::vector<Record> &expected,
                             unsigned stride, const char *why) {
        for (unsigned i = 0; i < actual.size(); ++i) {
            if (i / stride >= f.count || f.identities[i / stride].y == 0 || f.error && !f.seed) {
                require(std::memcmp(&actual[i], &expected[i], sizeof(Record)) == 0,
                        "DEM inactive/rejected state preserved");
                continue;
            }
            auto a = fidgets::tests::unpack(actual[i]), b = fidgets::tests::unpack(expected[i]);
            for (unsigned k = 0; k < 4; ++k) {
                float tolerance = 3e-5f + 3e-5f * std::abs(b[k]);
                if (!std::isfinite(a[k]) || std::abs(a[k] - b[k]) > tolerance)
                    std::fprintf(stderr, "%s case %u op %u record %u component %u: %.9g vs %.9g\n", why,
                                 test_case, operation, i, k, a[k], b[k]);
                require(std::isfinite(a[k]) && std::abs(a[k] - b[k]) <= tolerance, why);
            }
        }
    };
    const auto spheres = read(dg_spheres), motion = read(dg_motion);
    compare(spheres, f.expected_spheres, 1, "DEM CPU position");
    compare(motion, f.expected_motion, 2, "DEM CPU velocity/spin");
    compare(read(dg_rotation), f.expected_rotation, 1, "DEM CPU orientation");
    if (!f.error)
        require(hm.x == f.contacts, "DEM CPU contact count");
    const auto totals = [&](const std::vector<Record> &ps, const std::vector<Record> &vs) {
        std::array<double, 7> result{};
        for (unsigned i = 0; i < f.count; ++i)
            if (f.identities[i].y) {
                auto p = fidgets::tests::unpack(ps[i]), v = fidgets::tests::unpack(vs[2 * i]),
                     o = fidgets::tests::unpack(vs[2 * i + 1]);
                for (unsigned k = 0; k < 3; ++k) {
                    result[k] += double(v[k]) * v[3];
                    unsigned j = (k + 1) % 3, l = (k + 2) % 3;
                    result[k + 3] += (double(p[j]) * v[l] - double(p[l]) * v[j]) * v[3] + double(o[k]) * o[3];
                    result[6] += .5 * (double(v[k]) * v[k] * v[3] + double(o[k]) * o[k] * o[3]);
                }
            }
        return result;
    };
    if (!f.error) {
        auto before = totals(f.spheres, f.motion), after = totals(spheres, motion);
        if (f.conserves)
            for (unsigned k = 0; k < 6; ++k)
                require(std::abs(before[k] - after[k]) < 2e-4 * (1 + std::abs(before[k]) + f.count),
                        "DEM conserved linear/angular momentum");
        if (f.energy)
            require(std::abs(after[6] - before[6]) < .005 * before[6], "DEM elastic collision energy");
    }
    std::printf("dem-grain case=%u operation=%u grains=%u steps=%u contacts=%u error=%u bytes=%llu passed\n",
                test_case, operation, capacity, f.steps, hm.x, meta.z,
                (unsigned long long)dg_solver.resident_bytes());
}
#endif
