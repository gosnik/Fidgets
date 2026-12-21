#pragma once
bool rigid_grain_running = false, rigid_grain_submitting = false;
RigidGrainStep rg_solver;
fidgets::tests::RigidGrainCase rg_data;
std::array<Storage, 25> rg_input;
std::array<Storage, 17> rg_before, rg_probe, rg_after;
std::array<Storage, 7> rg_expected;
std::array<Storage, 5> rg_elastic_inputs;
Storage rg_node_forces, rg_node_stability;
Storage rg_late, rg_reset, rg_reset_body, rg_external;
sg_shader rg_copy_shader{};
sg_pipeline rg_copy_pipeline{};
unsigned rg_frame = 0;
std::array<float, 3> rg_loaded_plate{};
std::array<bool, 3> rg_have_loaded{};
RigidGrainInput rg_in() {
    auto &s = rg_input;
    return {{s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]},
            {s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19], s[20]},
            s[21],
            s[22],
            s[23],
            s[24]};
}
RigidGrainElasticInput rg_elastic_in() {
    const auto &e = rg_elastic_inputs;
    return {{e[0], e[1], e[2], e[3]},
            e[4],
            nullptr,
            nullptr,
            nullptr,
            rg_data.node_forces.empty() ? nullptr : &rg_node_forces,
            rg_data.node_stability.empty() ? nullptr : &rg_node_stability};
}
unsigned rg_state_count() { return rg_solver.has_elastic() ? 17 : 13; }
std::array<const Storage *, 17> rg_state() {
    return {&rg_input[0],
            &rg_input[1],
            &rg_input[2],
            &rg_input[8],
            &rg_input[9],
            &rg_solver.rigid().joint_history(),
            &rg_input[14],
            &rg_solver.grains().history(),
            &rg_solver.grains().history_keys(),
            &rg_solver.grains().history_metadata(),
            &rg_solver.boundary().history(),
            &rg_solver.boundary().history_keys(),
            &rg_solver.boundary().history_metadata(),
            &rg_elastic_inputs[0],
            &rg_elastic_inputs[1],
            &rg_solver.coupled().elastic().history(),
            &rg_solver.coupled().attachments().history()};
}
void rg_copy(const Storage &from, const Storage &to) {
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(rg_copy_pipeline);
    sg_bindings b{};
    b.views[0] = from.view();
    b.views[1] = to.view();
    sg_apply_bindings(&b);
    sg_dispatch((from.count() + 127) / 128, 1, 1);
    sg_end_pass();
}
void cleanup_rigid_grain_fixture() {
    rg_solver.shutdown();
    for (auto &s : rg_elastic_inputs)
        s.shutdown();
    rg_node_forces.shutdown();
    rg_node_stability.shutdown();
    for (auto &s : rg_input)
        s.shutdown();
    for (auto &s : rg_before)
        s.shutdown();
    for (auto &s : rg_probe)
        s.shutdown();
    for (auto &s : rg_after)
        s.shutdown();
    for (auto &s : rg_expected)
        s.shutdown();
    rg_late.shutdown();
    rg_external.shutdown();
    rg_reset.shutdown();
    rg_reset_body.shutdown();
    if (rg_copy_pipeline.id)
        sg_destroy_pipeline(rg_copy_pipeline);
    if (rg_copy_shader.id)
        sg_destroy_shader(rg_copy_shader);
    rg_copy_pipeline = {};
    rg_copy_shader = {};
    rigid_grain_submitting = false;
}
void submit_rigid_grain() {
    const auto &f = rg_data;
    const auto states = rg_state();
    const auto elastic = rg_elastic_in();
    for (unsigned batch = 0; batch < 4 && rg_frame < f.steps; ++batch, ++rg_frame) {
        for (unsigned i = 0; i < rg_state_count(); ++i)
            rg_copy(*states[i], rg_before[i]);
        rg_solver.prepare(rg_in(), nullptr, f.external.empty() ? nullptr : &rg_external,
                          f.mixed ? &elastic : nullptr);
        if (f.mixed) {
            bool rejected = false;
            try {
                rg_solver.prepare(rg_in(), nullptr, nullptr, &elastic);
            } catch (const std::logic_error &) {
                rejected = true;
            }
            require(rejected, "mixed interval cannot overwrite a pending proposal");
        }
        if (f.repeat)
            rg_solver.prepare(rg_in(), nullptr, f.external.empty() ? nullptr : &rg_external,
                              f.mixed ? &elastic : nullptr);
        for (unsigned i = 0; i < rg_state_count(); ++i)
            rg_copy(*states[i], rg_probe[i]);
        if (f.late) {
            const unsigned slots[] = {0, 7, 20, 13, 15};
            rg_copy(rg_late, f.late == 5 ? rg_elastic_inputs[3] : rg_input[slots[f.late]]);
        }
        rg_solver.commit(rg_in());
        if (f.mixed) {
            bool rejected = false;
            try {
                rg_solver.commit(rg_in());
            } catch (const std::logic_error &) {
                rejected = true;
            }
            require(rejected, "mixed interval cannot publish twice");
        }
        if (f.retry) {
            // Both shared gates were made sticky. Reset only those metadata inputs
            // through device commands and retry from the still accepted state.
            rg_copy(rg_reset, rg_input[7]);
            // The body prefix/opaque differ, so restore its own immutable snapshot.
            rg_copy(rg_reset_body, rg_input[20]);
            rg_solver.step(rg_in());
        }
    }
    if (rg_frame == f.steps) {
        for (unsigned i = 0; i < rg_state_count(); ++i)
            rg_copy(*states[i], rg_after[i]);
        rigid_grain_submitting = false;
    }
}
void run_rigid_grain() {
    cleanup_rigid_grain_fixture();
    std::printf("Rigid/grain fixture case %u op %u\n", test_case, operation);
    std::fflush(stdout);
    rg_data = fidgets::tests::rigid_grain_case(test_case, operation);
    auto &f = rg_data;
    auto &d = f.data;
    require(rg_solver.setup(f.config, nullptr, f.mixed ? &f.elastic_config : nullptr), "rigid/grain setup");
    std::array<std::vector<Record>, 25> input = {
        d.spheres,
        d.motion,
        d.rotation,
        d.grain_materials,
        d.grain_ids,
        d.grain_filters,
        std::vector<Record>(d.grain_settings.begin(), d.grain_settings.end()),
        {d.grain_meta},
        d.poses,
        d.velocities,
        d.properties,
        f.edges,
        f.definitions,
        {f.joint_meta},
        f.cache,
        {f.contact_meta},
        std::vector<Record>(d.body_settings.begin(), d.body_settings.end()),
        {f.primal},
        {f.joint_settings},
        {f.contact_settings},
        {d.body_meta},
        d.shapes,
        d.body_ids,
        d.body_filters,
        d.body_materials};
    for (unsigned i = 0; i < input.size(); ++i) {
        auto name = "physics-state-fixture-rg-input-" + std::to_string(i);
        require(rg_input[i].setup(input[i].size(), name.c_str(), input[i].data()), "rigid/grain input");
    }
    if (f.mixed) {
        const std::array<std::vector<Record>, 5> e = {
            f.node_positions,
            f.node_velocities,
            std::vector<Record>(f.elastic_settings.begin(), f.elastic_settings.end()),
            {f.elastic_metadata},
            {f.interface_settings}};
        for (unsigned i = 0; i < 5; ++i) {
            auto name = "physics-state-fixture-rg-elastic-" + std::to_string(i);
            require(rg_elastic_inputs[i].setup(e[i].size(), name.c_str(), e[i].data()),
                    "Mixed elastic input");
        }
        if (!f.node_forces.empty())
            require(rg_node_forces.setup(f.node_forces.size(), "physics-state-fixture-rg-node-forces",
                                         f.node_forces.data()),
                    "Mixed node force");
        if (!f.node_stability.empty())
            require(rg_node_stability.setup(f.node_stability.size(),
                                            "physics-state-fixture-rg-node-stability",
                                            f.node_stability.data()),
                    "Mixed node bounds");
    }
    if (!f.external.empty())
        require(rg_external.setup(f.external.size(), "physics-state-fixture-rg-external", f.external.data()),
                "Rigid/grain external loads");
    const auto states = rg_state();
    for (unsigned i = 0; i < rg_state_count(); ++i) {
        for (auto pair : {std::make_pair(&rg_before[i], "before"), std::make_pair(&rg_probe[i], "probe"),
                          std::make_pair(&rg_after[i], "after")}) {
            auto name = std::string("physics-state-fixture-rg-") + pair.second + "-" + std::to_string(i);
            require(pair.first->setup(states[i]->count(), name.c_str()), "rigid/grain snapshot");
        }
    }
    for (unsigned i = 0; i < (f.mixed ? 7u : 5u); ++i) {
        auto name = "physics-state-fixture-rg-expected-" + std::to_string(i);
        require(rg_expected[i].setup(f.expected[i].size(), name.c_str(), f.expected[i].data()),
                "rigid/grain expected");
    }
    const unsigned slots[] = {7, 7, 20, 13, 15};
    Record late = f.late == 5 ? f.elastic_metadata : input[slots[f.late]][0];
    late.z = 8;
    require(rg_late.setup(1, "physics-state-fixture-rg-late", &late) &&
                rg_reset.setup(1, "physics-state-fixture-rg-reset", &d.grain_meta) &&
                rg_reset_body.setup(1, "physics-state-fixture-rg-reset-body", &d.body_meta),
            "rigid/grain commands");
    rg_copy_shader = sg_make_shader(world_surface_history_shader_desc(sg_query_backend()));
    require(sg_query_shader_state(rg_copy_shader) == SG_RESOURCESTATE_VALID, "rigid/grain copy shader");
    sg_pipeline_desc p{};
    p.compute = true;
    p.shader = rg_copy_shader;
    rg_copy_pipeline = sg_make_pipeline(&p);
    require(sg_query_pipeline_state(rg_copy_pipeline) == SG_RESOURCESTATE_VALID, "rigid/grain copy pipeline");
    bool rejected = false;
    try {
        rg_solver.commit(rg_in());
    } catch (const std::logic_error &) {
        rejected = true;
    }
    require(rejected, "rigid/grain unprepared commit");
#if defined(__EMSCRIPTEN__)
    EM_ASM({
        if (window.__computeAudit)
            window.__computeAudit.begin();
    });
#endif
    const auto elastic = rg_elastic_in();
    if (f.seed)
        rg_solver.step(rg_in(), f.mixed ? &elastic : nullptr);
    rg_frame = 0;
    rigid_grain_submitting = true;
    submit_rigid_grain();
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_rigid_grain() {
    const auto &f = rg_data;
    const auto &d = f.data;
    auto gm = read(rg_input[7])[0], bm = read(rg_input[20])[0];
    if (gm.z != f.error || bm.z != f.error)
        std::fprintf(stderr, "rigid/grain errors %u/%u expected %u\n", gm.z, bm.z, f.error);
    require(gm.z == f.error && bm.z == f.error, "rigid/grain common error");
    require(gm.x == d.grain_meta.x && bm.x == d.body_meta.x && gm.y == (f.error ? 0 : gm.x) &&
                bm.y == (f.error ? 0 : bm.x),
            "rigid/grain counts");
    auto exact = [](const auto &a, const auto &b, const char *why) {
        require(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(Record)) == 0, why);
    };
    for (unsigned i = 0; i < rg_state_count(); ++i) {
        auto before = read(rg_before[i]);
        exact(before, read(rg_probe[i]), "rigid/grain prepare published state/history");
        if (f.error)
            exact(before, read(rg_after[i]), "rigid/grain rollback changed state/history");
    }
    if (f.mixed) {
        const auto e = read(rg_elastic_inputs[3])[0];
        require(e.x == f.node_positions.size() && e.y == (f.error ? 0 : e.x) && e.z == f.error &&
                    e.w == f.elastic_metadata.w,
                "All three domains share the acceptance gate");
        if (!f.error || f.seed)
            for (unsigned channel = 0; channel < 2; ++channel) {
                const auto state = read(rg_after[13 + channel]);
                unsigned failures = 0;
                float maximum_error = 0;
                for (unsigned i = 0; i < state.size(); ++i) {
                    const auto a = fidgets::tests::unpack(state[i]),
                               b = fidgets::tests::unpack(f.expected[5 + channel][i]);
                    require(state[i].w == f.expected[5 + channel][i].w, "Mixed elastic identity/mass");
                    for (unsigned k = 0; k < 3; ++k) {
                        const float tolerance = (channel ? .005f : .0003f) + .001f * std::abs(b[k]);
                        maximum_error = std::max(maximum_error, std::abs(a[k] - b[k]));
                        if (!(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < tolerance)) {
                            if (failures < 20)
                                std::fprintf(stderr, "mixed elastic %u/%u/%u actual=%.9g expected=%.9g tolerance=%.9g\n",
                                             channel, i, k, a[k], b[k], tolerance);
                            ++failures;
                        }
                    }
                }
                std::printf("mixed elastic channel=%u max-error=%.9g failures=%u\n", channel,
                            maximum_error, failures);
                require(!failures, "Mixed CPU elastic trajectory");
            }
        if (f.seed) {
            const auto history = read(rg_before[15]);
            require(std::any_of(history.begin(), history.end(),
                                [](Record r) { return (r.x & 0x7fffffffu) != 0; }),
                    "Mixed rollback retains loaded elastic history");
        }
    }
    if (test_case >= 23 && test_case <= 25) {
        require(read(rg_before[9])[0].x == 1 && read(rg_before[12])[0].x == 1,
                "rigid/grain rollback fixture has both contact histories");
        require(read(rg_before[5])[0].x == 1, "rigid/grain seeded joint history");
        require(fidgets::tests::unpack(read(rg_before[6])[9])[0] > 0,
                "rigid/grain seeded rigid contact penalty");
    }
    const unsigned n = d.config.grains, m = d.config.bodies;
    if (test_case == 26) {
        auto grain_loads = read(rg_solver.boundary().grain_accumulated());
        auto body_loads = read(rg_solver.boundary().body_accumulated());
        const float dt = fidgets::tests::unpack(d.grain_settings[0])[0];
        for (unsigned i = 0; i < d.grain_meta.x; ++i)
            require(dt * std::sqrt(2 * fidgets::tests::unpack(grain_loads[3 * i + 2])[0]) < .2f,
                    "individual grain load remains stable");
        require(dt * std::sqrt(2 * fidgets::tests::unpack(body_loads[2])[0]) > .2f,
                "summed body load rejects interval");
    }
    if (test_case == 38 || test_case == 39) {
        const auto base = fidgets::tests::unpack(read(rg_solver.boundary().grain_accumulated())[2]);
        const auto extra = fidgets::tests::unpack(f.external[2]);
        const auto total = fidgets::tests::unpack(read(rg_solver.grains().accumulated())[2]);
        const float dt = fidgets::tests::unpack(d.grain_settings[0])[0],
                    limit = fidgets::tests::unpack(d.grain_settings[1])[1];
        const auto stable = [&](const auto &b) {
            return dt * std::sqrt(2 * b[0]) <= limit && 2 * dt * b[1] <= limit;
        };
        require(stable(base) && stable(extra), "Individual external and boundary bounds are safe");
        require(!stable(total), "Combined external and boundary response rejects interval");
        for (unsigned k = 0; k < 2; ++k)
            require(std::abs(total[k] - base[k] - extra[k]) < .0001f * (1 + total[k]),
                    "Combined K/D includes both inputs");
    }
    if (test_case == 40) {
        const auto tangent = fidgets::tests::unpack(read(rg_before[10])[1]);
        require(tangent[0] * tangent[0] + tangent[1] * tangent[1] + tangent[2] * tangent[2] > 0,
                "External-load rollback preserves nonzero friction history");
    }
    if (test_case == 27) {
        const auto p = fidgets::tests::unpack(read(rg_solver.proposed_body_poses())[0]);
        require(std::abs(p[0]) > .025f, "joint correction triggers post-solve travel bound");
    }
    for (unsigned k = 0; !f.error && k < 5; ++k) {
        auto actual = read(rg_after[k]);
        for (unsigned i = 0; i < actual.size(); ++i) {
            const bool body = k >= 3;
            unsigned slot = body ? i % m : k == 1 ? i / 2 : i;
            bool alive = body ? slot < d.body_meta.x && d.body_ids[slot].y == 1
                              : slot < d.grain_meta.x && d.grain_ids[slot].y == 1;
            const bool fixed = body && d.velocities[slot].w == 0;
            auto a = fidgets::tests::unpack(actual[i]), e = fidgets::tests::unpack(f.expected[k][i]);
            for (unsigned j = 0; j < 4; ++j) {
                bool floating = alive && !fixed && !(body && d.velocities[slot].w == 2 && k == 4) &&
                                (j < 3 || k == 2 || k == 3 && i >= m);
                if (!floating) {
                    require((&actual[i].x)[j] == (&f.expected[k][i].x)[j],
                            "rigid/grain inactive/reserved bits");
                    continue;
                }
                const float tolerance = body && d.velocities[slot].w == 2
                                            ? 2e-6f + 2e-7f * std::abs(e[j])
                                            : (k == 1 || k == 4 ? .005f : 3e-4f) + 1e-3f * std::abs(e[j]);
                if (!(std::isfinite(a[j]) && std::abs(a[j] - e[j]) <= tolerance))
                    std::fprintf(stderr, "rigid/grain state %u/%u/%u actual=%g expected=%g tolerance=%g\n", k,
                                 i, j, a[j], e[j], tolerance);
                require(std::isfinite(a[j]) && std::abs(a[j] - e[j]) <= tolerance,
                        "rigid/grain CPU trajectory");
            }
        }
    }
    if (f.conserves) {
        auto g = fidgets::tests::unpack(read(rg_after[1])[0]),
             b = fidgets::tests::unpack(read(rg_after[4])[0]);
        const float mass = fidgets::tests::unpack(d.properties[0])[0];
        for (unsigned k = 0; k < 3; ++k)
            require(std::abs(g[k] * g[3] + b[k] * mass) < 1e-5f, "rigid/grain isolated linear momentum");
        if (test_case == 32) {
            using namespace fidgets::avbd;
            auto vec = [](const Record &r) {
                auto v = fidgets::tests::unpack(r);
                return float3{v[0], v[1], v[2]};
            };
            const auto gs = read(rg_after[0]), gv = read(rg_after[1]), bs = read(rg_after[3]),
                       bv = read(rg_after[4]);
            auto rawq = fidgets::tests::unpack(bs[m]);
            quat q{rawq[0], rawq[1], rawq[2], rawq[3]};
            auto props = fidgets::tests::unpack(d.properties[0]);
            float3 inertia{props[1], props[2], props[3]};
            auto local = rotate(quat{-q.x, -q.y, -q.z, q.w}, vec(bv[m]));
            float3 spin = rotate(q, float3{inertia.x * local.x, inertia.y * local.y, inertia.z * local.z});
            float3 angular = cross(vec(gs[0]), vec(gv[0]) * g[3]) +
                             vec(gv[1]) * fidgets::tests::unpack(gv[1])[3] +
                             cross(vec(bs[0]), vec(bv[0]) * mass) + spin;
            require(length(angular) < 1e-5f, "rigid/grain isolated angular momentum");
        }
    }
    if (test_case == 9) {
        rg_loaded_plate[operation] = fidgets::tests::unpack(read(rg_after[3])[0])[2];
        rg_have_loaded[operation] = true;
    }
    if (test_case == 10 && rg_have_loaded[operation])
        require(fidgets::tests::unpack(read(rg_after[3])[0])[2] - rg_loaded_plate[operation] > 1e-9f,
                "grain load increases platform sag");
    std::printf("rigid-grain case=%u operation=%u steps=%u errors=%u passed\n", test_case, operation, f.steps,
                gm.z);
}
#endif
