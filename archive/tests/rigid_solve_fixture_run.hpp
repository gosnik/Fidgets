#pragma once
bool solving_rigid = false;
RigidSolve rigid_solve;
Storage mixed_command, mixed_graph_snapshot;
sg_shader mixed_advance_shader{};
sg_pipeline mixed_advance_pipeline{};
Storage mixed_pose, mixed_velocity, mixed_properties, mixed_edges, mixed_definitions, mixed_joint_meta;
Storage mixed_cache, mixed_contact_meta, mixed_integration_settings, mixed_primal_settings,
    mixed_joint_settings, mixed_contact_settings;
fidgets::tests::RigidSolveCase mixed_data;
fidgets::tests::RigidSolveReference mixed_expected;
void cleanup_rigid_solve_fixture() {
    rigid_solve.shutdown();
    mixed_command.shutdown();
    mixed_graph_snapshot.shutdown();
    if (mixed_advance_pipeline.id)
        sg_destroy_pipeline(mixed_advance_pipeline);
    if (mixed_advance_shader.id)
        sg_destroy_shader(mixed_advance_shader);
    mixed_advance_pipeline = {};
    mixed_advance_shader = {};
    for (auto *s : {&mixed_pose, &mixed_velocity, &mixed_properties, &mixed_edges, &mixed_definitions,
                    &mixed_joint_meta, &mixed_cache, &mixed_contact_meta, &mixed_integration_settings,
                    &mixed_primal_settings, &mixed_joint_settings, &mixed_contact_settings})
        s->shutdown();
}
void run_rigid_solve() {
    mixed_data = fidgets::tests::rigid_solve_case(test_case, operation);
    const auto &f = mixed_data;
    const auto &c = f.contacts;
    const auto &b = c.bodies;
    capacity = b.capacity;
    RigidSolveConfig config{capacity, unsigned(f.edges.size()), c.graph.config.edge_capacity,
                            c.graph.config.max_colors, c.graph.config.max_rounds, c.iterations};
    // Exercise indirect colors against the same CPU oracle, including an empty
    // graph, a rejected schedule and a contact that adds a color on frame two.
    if (operation == 1) {
        config.fused_body_limit = 0;
        config.color_dispatch = ColorDispatchPolicy::indirect;
    }
    if (operation == 2)
        config.fused_body_limit = 0;
    require(rigid_solve.setup(config, f.history.data()), "combined rigid setup");
    require(mixed_pose.setup(2 * capacity, "physics-state-mixed-pose", b.pose.data()), "mixed pose");
    require(mixed_velocity.setup(3 * capacity, "physics-state-mixed-velocity", b.velocity.data()),
            "mixed velocity");
    require(mixed_properties.setup(capacity, "physics-state-mixed-properties", b.properties.data()),
            "mixed properties");
    require(mixed_edges.setup(f.edges.size(), "physics-state-mixed-edges", f.edges.data()), "mixed edges");
    require(mixed_definitions.setup(f.definitions.size(), "physics-state-mixed-definitions",
                                    f.definitions.data()),
            "mixed definitions");
    require(mixed_cache.setup(c.cache.size(), "physics-state-mixed-cache", c.cache.data()), "mixed cache");
    require(mixed_integration_settings.setup(2, "physics-state-mixed-integration-settings", b.settings),
            "mixed integration settings");
    require(mixed_primal_settings.setup(1, "physics-state-mixed-primal-settings", &b.primal_step),
            "mixed primal settings");
    require(mixed_joint_settings.setup(1, "physics-state-mixed-joint-settings", &f.joint_settings),
            "mixed joint settings");
    require(mixed_contact_settings.setup(1, "physics-state-mixed-contact-settings", &c.settings),
            "mixed contact settings");
    Record jm{b.count, f.joint_count, 0, 0x12345678}, cm{b.count, c.graph.edge_count, 0, 0x12345678},
        m{b.count, 0, test_case == 16 ? 1048576u : 0u, 0x12345678};
    if (f.appearing_contact)
        cm.y = 0;
    if (test_case == 14)
        jm.y = f.edges.size() + 1;
    if (test_case == 15)
        cm.x = b.count + 1;
    require(mixed_joint_meta.setup(1, "physics-state-mixed-joint-meta", &jm), "mixed joint meta");
    require(mixed_contact_meta.setup(1, "physics-state-mixed-contact-meta", &cm), "mixed contact meta");
    require(metadata.setup(1, "physics-state-fixture-meta", &m), "mixed physics meta");
    if (f.appearing_contact) {
        if (!mixed_advance_shader.id) {
            mixed_advance_shader =
                sg_make_shader(rigid_solve_fixture_advance_shader_desc(sg_query_backend()));
            require(sg_query_shader_state(mixed_advance_shader) == SG_RESOURCESTATE_VALID,
                    "mixed advance shader");
            sg_pipeline_desc p{};
            p.compute = true;
            p.shader = mixed_advance_shader;
            mixed_advance_pipeline = sg_make_pipeline(&p);
            require(sg_query_pipeline_state(mixed_advance_pipeline) == SG_RESOURCESTATE_VALID,
                    "mixed advance pipeline");
        }
        Record command{b.count, c.graph.edge_count, 0, 0x12345678};
        require(mixed_command.setup(1, "physics-state-mixed-command", &command), "mixed contact command");
        require(mixed_graph_snapshot.setup(1, "physics-state-mixed-graph-snapshot"),
                "mixed first graph snapshot");
    }
    mixed_expected = fidgets::tests::rigid_solve_reference(f);
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            function copy(p, n) { return Array.from(HEAPU32.subarray(p >>> 2, (p >>> 2) + n)); }
            window.computeRigidExpected = ({
                pose : copy($0, $4 * 8),
                velocity : copy($1, $4 * 12),
                cache : copy($2, $5 * 44),
                history : copy($3, $6 * 20)
            });
            window.computeRigidInitial = ({
                pose : copy($7, $4 * 8),
                velocity : copy($8, $4 * 12),
                cache : copy($9, $5 * 44),
                history : copy($10, $6 * 20)
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        mixed_expected.pose.data(), mixed_expected.velocity.data(), mixed_expected.cache.data(),
        mixed_expected.history.data(), capacity, c.graph.config.edge_capacity, f.edges.size(), b.pose.data(),
        b.velocity.data(), c.cache.data(), f.history.data());
#endif
    for (unsigned frame = 0; frame < c.steps; ++frame) {
        rigid_solve.step({mixed_pose, mixed_velocity, mixed_properties, mixed_edges, mixed_definitions,
                          mixed_joint_meta, mixed_cache, mixed_contact_meta, mixed_integration_settings,
                          mixed_primal_settings, mixed_joint_settings, mixed_contact_settings, metadata});
        if (f.appearing_contact && frame == 0) {
            sg_pass p{};
            p.compute = true;
            sg_begin_pass(&p);
            sg_apply_pipeline(mixed_advance_pipeline);
            sg_bindings bindings{};
            bindings.views[0] = rigid_solve.graph_metadata().view();
            bindings.views[1] = mixed_contact_meta.view();
            bindings.views[2] = mixed_command.view();
            bindings.views[3] = mixed_graph_snapshot.view();
            sg_apply_bindings(&bindings);
            sg_dispatch(1, 1, 1);
            sg_end_pass();
        }
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_rigid_solve() {
    const auto &f = mixed_data;
    const auto &c = f.contacts;
    const auto &b = c.bodies;
    auto m = read(metadata)[0];
    if (m.z != c.error)
        std::fprintf(stderr, "mixed actual error=%u expected=%u\n", m.z, c.error);
    require(m.x == b.count && m.y == (c.error ? 0 : b.count) && m.z == c.error && m.w == 0x12345678,
            "mixed physics gate");
    auto pose = read(mixed_pose), velocity = read(mixed_velocity), cache = read(mixed_cache),
         history = read(rigid_solve.joint_history());
    auto exact = [&](const std::vector<Record> &a, const std::vector<Record> &e, const char *message) {
        require(a.size() == e.size() && std::memcmp(a.data(), e.data(), a.size() * sizeof(Record)) == 0,
                message);
    };
    if (c.error) {
        exact(pose, b.pose, "mixed rejected pose bits");
        exact(velocity, b.velocity, "mixed rejected velocity bits");
        exact(cache, c.cache, "mixed rejected contact history");
        exact(history, f.history, "mixed rejected joint history");
    } else {
        auto gm = read(rigid_solve.graph_metadata())[0], gd = read(rigid_solve.graph_diagnostics())[0];
        require(gm.x == b.count && gm.z == 0 && gd.x == f.joint_count + c.graph.edge_count,
                "combined graph counts");
        if (test_case == 4 || test_case == 5 || test_case == 8 || test_case == 20)
            require(gm.y == 3, "union triangle requires three colors");
        if (f.appearing_contact) {
            auto before = read(mixed_graph_snapshot)[0];
            require(before.y == 2 && before.z == 0,
                    "device contact insertion recolors union from two to three");
        }
        for (unsigned i = 0; i < capacity; ++i) {
            const auto mode = b.velocity[i].w;
            if (i >= b.count || mode == 0) {
                for (unsigned j = 0; j < 2; ++j)
                    require(std::memcmp(&pose[j * capacity + i], &b.pose[j * capacity + i], sizeof(Record)) ==
                                0,
                            "mixed fixed pose");
                for (unsigned j = 0; j < 3; ++j)
                    require(std::memcmp(&velocity[j * capacity + i], &b.velocity[j * capacity + i],
                                        sizeof(Record)) == 0,
                            "mixed fixed velocity");
                continue;
            }
            auto p = fidgets::tests::unpack(pose[i]), ep = fidgets::tests::unpack(mixed_expected.pose[i]);
            auto q = fidgets::tests::unpack(pose[capacity + i]),
                 eq = fidgets::tests::unpack(mixed_expected.pose[capacity + i]);
            double norm = 0, dot = 0;
            for (unsigned k = 0; k < 4; ++k) {
                norm += double(q[k]) * q[k];
                dot += double(q[k]) * eq[k];
            }
            require(std::abs(norm - 1) < 2e-5, "mixed unit quaternion");
            require(pose[i].w == b.pose[i].w, "mixed pose reserved word");
            for (unsigned k = 0; k < 3; ++k)
                require(std::isfinite(p[k]) && std::abs(p[k] - ep[k]) < 3e-4f + 2e-6f * std::abs(ep[k]),
                        "mixed CPU position");
            for (unsigned k = 0; k < 4; ++k)
                require(std::isfinite(q[k]) && std::abs(q[k] - (dot < 0 ? -eq[k] : eq[k])) < 5e-4f,
                        "mixed CPU orientation");
            for (unsigned j = 0; j < 3; ++j) {
                auto v = fidgets::tests::unpack(velocity[j * capacity + i]),
                     ev = fidgets::tests::unpack(mixed_expected.velocity[j * capacity + i]);
                require(velocity[j * capacity + i].w == b.velocity[j * capacity + i].w,
                        "mixed velocity reserved word");
                for (unsigned k = 0; k < 3; ++k) {
                    if (!(std::isfinite(v[k]) && std::abs(v[k] - ev[k]) < 2e-3f + 1e-3f * std::abs(ev[k])))
                        std::fprintf(stderr, "mixed velocity %u/%u/%u actual=%g expected=%g\n", i, j, k, v[k],
                                     ev[k]);
                    require(std::isfinite(v[k]) && std::abs(v[k] - ev[k]) < 2e-3f + 1e-3f * std::abs(ev[k]),
                            "mixed CPU velocity");
                }
            }
        }
        for (unsigned i = 0; i < c.graph.edge_count; ++i) {
            require(cache[11 * i + 7].w == mixed_expected.cache[11 * i + 7].w, "mixed contact stick");
            for (unsigned j = 8; j <= 9; ++j) {
                auto a = fidgets::tests::unpack(cache[11 * i + j]),
                     e = fidgets::tests::unpack(mixed_expected.cache[11 * i + j]);
                for (unsigned k = 0; k < 3; ++k) {
                    float tol = j == 8 ? .02f + .005f * std::abs(e[k]) : .05f + .02f * std::abs(e[k]);
                    if (!(std::isfinite(a[k]) && std::abs(a[k] - e[k]) < tol))
                        std::fprintf(stderr, "mixed contact %u/%u/%u actual=%g expected=%g\n", i, j, k, a[k],
                                     e[k]);
                    require(std::isfinite(a[k]) && std::abs(a[k] - e[k]) < tol, "mixed contact CPU history");
                }
            }
            auto l = fidgets::tests::unpack(cache[11 * i + 8]);
            float bound = -l[0] * fidgets::tests::unpack(cache[11 * i + 10])[0];
            require(l[0] <= 0 && std::hypot(l[1], l[2]) <= bound + 1e-4f * (1 + bound), "mixed Coulomb cone");
        }
        for (unsigned i = 0; i < f.joint_count; ++i) {
            require(std::memcmp(&history[5 * i], &mixed_expected.history[5 * i], sizeof(Record)) == 0,
                    "mixed joint identity");
            for (unsigned j = 1; j < 5; ++j) {
                auto a = fidgets::tests::unpack(history[5 * i + j]),
                     e = fidgets::tests::unpack(mixed_expected.history[5 * i + j]);
                for (unsigned k = 0; k < 3; ++k) {
                    float tol = j < 3 ? .002f + .003f * std::abs(e[k]) : .02f + .02f * std::abs(e[k]);
                    if (!(std::isfinite(a[k]) && std::abs(a[k] - e[k]) < tol))
                        std::fprintf(stderr, "mixed joint %u/%u/%u actual=%g expected=%g\n", i, j, k, a[k],
                                     e[k]);
                    require(std::isfinite(a[k]) && std::abs(a[k] - e[k]) < tol, "mixed joint CPU history");
                }
            }
        }
        if (test_case == 4 || test_case == 5 || test_case == 8) {
            fidgets::avbd::float3 momentum{};
            for (unsigned i = 0; i < b.count; ++i)
                momentum +=
                    fidgets::tests::cache_vec(velocity[i]) * fidgets::tests::unpack(b.properties[i])[0];
            require(fidgets::avbd::length(momentum) < .01f, "mixed isolated assembly momentum");
        }
    }
    std::printf("rigid_solve case=%u operation=%u iterations=%u steps=%u bodies=%u errors=%u passed\n",
                test_case, operation, c.iterations, c.steps, m.y, m.z);
}
#endif
