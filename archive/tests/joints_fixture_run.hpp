#pragma once
bool solving_joints = false;
RigidJoints rigid_joints;
Storage joints_definitions, joints_settings, joints_schedule_meta;
fidgets::tests::JointsCase joints_data;
fidgets::tests::JointsReference joints_expected;
sg_shader joint_probe_shader{};
sg_pipeline joint_probe_pipeline{};
Storage joint_probe_snapshot, joint_probe_stats, joint_probe_parameters;
std::vector<sg_view> joint_probe_views;
void cleanup_joint_probe() {
    for (auto v : joint_probe_views)
        sg_destroy_view(v);
    joint_probe_views.clear();
    joint_probe_snapshot.shutdown();
    joint_probe_stats.shutdown();
    joint_probe_parameters.shutdown();
    if (joint_probe_pipeline.id)
        sg_destroy_pipeline(joint_probe_pipeline);
    if (joint_probe_shader.id)
        sg_destroy_shader(joint_probe_shader);
    joint_probe_pipeline = {};
    joint_probe_shader = {};
}
void run_joints() {
    joints_data = fidgets::tests::joints_case(test_case, operation);
    const auto &f = joints_data;
    const auto &b = f.bodies;
    capacity = b.capacity;
    require(rigid_joints.setup({capacity, f.graph.config.edge_capacity, f.graph.config.max_colors},
                               f.history.data()),
            "joint solver setup/history");
    auto old = constraint_schedule.config();
    auto cfg = f.graph.config;
    if (old.vertex_capacity != cfg.vertex_capacity || old.edge_capacity != cfg.edge_capacity ||
        old.max_colors != cfg.max_colors || old.max_rounds != cfg.max_rounds)
        require(constraint_schedule.setup(cfg), "joint graph setup");
    if (rigid_primal.capacity() != capacity)
        require(rigid_primal.setup(capacity), "joint primal setup");
    if (rigid_integration.capacity() != capacity)
        require(rigid_integration.setup(capacity), "joint integration setup");
    require(collider_current.setup(2 * capacity, "physics-state-fixture-collider-current", b.pose.data()),
            "joint poses");
    require(integration_velocity.setup(3 * capacity, "physics-state-fixture-integration-velocity",
                                       b.velocity.data()),
            "joint velocities");
    require(primal_properties.setup(capacity, "physics-state-fixture-primal-properties", b.properties.data()),
            "joint body properties");
    require(integration_settings.setup(2, "physics-state-fixture-integration-settings", b.settings),
            "joint integration settings");
    require(primal_step.setup(1, "physics-state-fixture-primal-step", &b.primal_step), "joint primal step");
    require(
        schedule_vertices.setup(capacity, "physics-state-fixture-schedule-vertices", f.graph.vertices.data()),
        "joint graph vertices");
    require(
        schedule_edges.setup(cfg.edge_capacity, "physics-state-fixture-schedule-edges", f.graph.edges.data()),
        "joint graph edges");
    require(joints_definitions.setup(3 * cfg.edge_capacity, "physics-state-fixture-joint-definitions",
                                     f.definitions.data()),
            "joint definitions");
    require(joints_settings.setup(1, "physics-state-fixture-joint-settings", &f.settings), "joint settings");
    const Record graph_meta{b.count, f.graph.edge_count, 0, 0x12345678},
        world_meta{b.count, 0, test_case == 18 ? 1048576u : 0u, 0x12345678};
    require(joints_schedule_meta.setup(1, "physics-state-fixture-joint-schedule-meta", &graph_meta),
            "joint graph metadata");
    require(metadata.setup(1, "physics-state-fixture-meta", &world_meta), "joint world metadata");
    for (auto v : joint_probe_views)
        sg_destroy_view(v);
    joint_probe_views.clear();
    if (!joint_probe_shader.id) {
        joint_probe_shader = sg_make_shader(joints_fixture_probe_shader_desc(sg_query_backend()));
        require(sg_query_shader_state(joint_probe_shader) == SG_RESOURCESTATE_VALID, "joint probe shader");
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = joint_probe_shader;
        joint_probe_pipeline = sg_make_pipeline(&p);
        require(sg_query_pipeline_state(joint_probe_pipeline) == SG_RESOURCESTATE_VALID,
                "joint probe pipeline");
    }
    std::vector<Record> probe_params(cfg.max_colors * 2 * 16), probe_zero(capacity);
    for (unsigned color = 0; color < cfg.max_colors; ++color)
        for (unsigned mode = 0; mode < 2; ++mode)
            probe_params[(2 * color + mode) * 16] = {capacity, color, mode, 0};
    require(joint_probe_snapshot.setup(2 * capacity, "physics-state-joint-probe-snapshot"),
            "joint probe snapshot");
    require(joint_probe_stats.setup(capacity, "physics-state-joint-probe-stats", probe_zero.data()),
            "joint probe stats");
    require(joint_probe_parameters.setup(probe_params.size(), "physics-state-joint-probe-parameters",
                                         probe_params.data()),
            "joint probe parameters");
    for (unsigned i = 0; i < cfg.max_colors * 2; ++i) {
        sg_view_desc v{};
        v.storage_buffer.buffer = joint_probe_parameters.buffer();
        v.storage_buffer.offset = i * 256;
        auto view = sg_make_view(&v);
        require(sg_query_view_state(view) == SG_RESOURCESTATE_VALID, "joint probe parameter view");
        joint_probe_views.push_back(view);
    }
    joints_expected = fidgets::tests::joints_reference(f);
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeJointsExpected = ({
                pose : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $3 * 8)),
                velocity : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + $3 * 12)),
                history : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $4 * 20))
            });
            window.computeJointsInitial = ({
                pose : Array.from(HEAPU32.subarray($5 >>> 2, ($5 >>> 2) + $3 * 8)),
                velocity : Array.from(HEAPU32.subarray($6 >>> 2, ($6 >>> 2) + $3 * 12)),
                history : Array.from(HEAPU32.subarray($7 >>> 2, ($7 >>> 2) + $4 * 20)),
                properties : Array.from(HEAPU32.subarray($8 >>> 2, ($8 >>> 2) + $3 * 4))
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        joints_expected.pose.data(), joints_expected.velocity.data(), joints_expected.history.data(),
        capacity, cfg.edge_capacity, b.pose.data(), b.velocity.data(), f.history.data(), b.properties.data());
#endif
    const auto graph = constraint_schedule.build(schedule_vertices, schedule_edges, joints_schedule_meta);
    const auto probe = [&](unsigned color, unsigned mode) {
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(joint_probe_pipeline);
        sg_bindings bindings{};
        bindings.views[0] = rigid_integration.working().view();
        bindings.views[1] = rigid_joints.selected_properties().view();
        bindings.views[2] = primal_properties.view();
        bindings.views[3] = graph.colors.view();
        bindings.views[4] = joint_probe_snapshot.view();
        bindings.views[5] = joint_probe_stats.view();
        bindings.views[6] = metadata.view();
        bindings.views[7] = joint_probe_views[2 * color + mode];
        sg_apply_bindings(&bindings);
        sg_dispatch((capacity + 127) / 128, 1, 1);
        sg_end_pass();
    };
    for (unsigned frame = 0; frame < f.steps; ++frame) {
        rigid_joints.begin(collider_current, schedule_edges, joints_definitions, joints_settings, graph,
                           constraint_schedule.diagnostics(), joints_schedule_meta, metadata);
        rigid_integration.begin(collider_current, integration_velocity, primal_properties,
                                integration_settings, metadata);
        for (unsigned iteration = 0; iteration < f.iterations; ++iteration) {
            for (unsigned color = 0; color < cfg.max_colors; ++color) {
                if (iteration == 0)
                    probe(color, 0);
                rigid_joints.assemble(color, rigid_integration.working(), primal_properties, metadata);
                rigid_primal.solve(rigid_integration.working(), rigid_integration.target(),
                                   rigid_joints.selected_properties(), rigid_joints.force_blocks(),
                                   primal_step, metadata);
                if (iteration == 0)
                    probe(color, 1);
            }
            rigid_joints.dual(rigid_integration.working(), metadata);
        }
        rigid_integration.finish(collider_current, integration_velocity, primal_properties,
                                 integration_settings, metadata);
        rigid_joints.commit(metadata);
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_joints() {
    const auto &f = joints_data;
    const auto &b = f.bodies;
    double max_history_error = 0, max_history_scaled = 0;
    auto m = read(metadata)[0];
    auto probe = read(joint_probe_stats);
    for (unsigned i = 0; i < capacity; ++i) {
        require(probe[i].x == 0, "joint color mask and nonselected pose preservation");
        if (!f.error)
            require(probe[i].y == (i < b.count && b.properties[i].x != 0 ? f.steps : 0),
                    "each writable joint body selected once per color sweep");
    }
    auto pose = read(collider_current), velocity = read(integration_velocity),
         history = read(rigid_joints.history());
    if (m.z != f.error)
        std::fprintf(stderr, "joints case=%u op=%u error=%u expected=%u\n", test_case, operation, m.z,
                     f.error);
    require(m.x == b.count && m.w == 0x12345678 && m.z == f.error && m.y == (f.error ? 0 : b.count),
            "joint world metadata");
    if (f.error) {
        require(std::memcmp(pose.data(), b.pose.data(), pose.size() * sizeof(Record)) == 0,
                "joint failure preserves poses");
        require(std::memcmp(velocity.data(), b.velocity.data(), velocity.size() * sizeof(Record)) == 0,
                "joint failure preserves velocities");
        require(std::memcmp(history.data(), f.history.data(), history.size() * sizeof(Record)) == 0,
                "joint failure preserves committed history");
    } else {
        for (unsigned i = 0; i < capacity; ++i) {
            if (i >= b.count || b.properties[i].x == 0) {
                for (unsigned k = 0; k < 2; ++k)
                    require(std::memcmp(&pose[k * capacity + i], &b.pose[k * capacity + i], sizeof(Record)) ==
                                0,
                            "fixed joint body pose bits");
                for (unsigned k = 0; k < 3; ++k)
                    require(std::memcmp(&velocity[k * capacity + i], &b.velocity[k * capacity + i],
                                        sizeof(Record)) == 0,
                            "fixed joint body velocity bits");
                continue;
            }
            auto p = fidgets::tests::unpack(pose[i]), ep = fidgets::tests::unpack(joints_expected.pose[i]),
                 q = fidgets::tests::unpack(pose[capacity + i]),
                 eq = fidgets::tests::unpack(joints_expected.pose[capacity + i]);
            require(pose[i].w == b.pose[i].w, "joint position reserved word");
            double norm = 0, dot = 0;
            for (unsigned k = 0; k < 4; ++k) {
                norm += double(q[k]) * q[k];
                dot += double(q[k]) * eq[k];
            }
            require(std::abs(norm - 1) < 2e-5, "joint quaternion norm");
            for (unsigned k = 0; k < 3; ++k)
                require(std::isfinite(p[k]) && std::abs(p[k] - ep[k]) < 3e-4f + 2e-4f * std::abs(ep[k]),
                        "colored joint CPU position");
            for (unsigned k = 0; k < 4; ++k)
                require(std::isfinite(q[k]) && std::abs(q[k] - (dot < 0 ? -eq[k] : eq[k])) < 5e-4f,
                        "colored joint CPU rotation");
            for (unsigned j = 0; j < 3; ++j) {
                auto v = fidgets::tests::unpack(velocity[j * capacity + i]),
                     ev = fidgets::tests::unpack(joints_expected.velocity[j * capacity + i]);
                require(velocity[j * capacity + i].w == b.velocity[j * capacity + i].w,
                        "joint velocity reserved word");
                for (unsigned k = 0; k < 3; ++k)
                    require(std::isfinite(v[k]) && std::abs(v[k] - ev[k]) < 2e-3f + 5e-4f * std::abs(ev[k]),
                            "colored joint CPU velocity");
            }
        }
        for (unsigned i = 0; i < f.graph.config.edge_capacity; ++i) {
            if (i >= f.graph.edge_count) {
                for (unsigned k = 0; k < 5; ++k)
                    require(std::memcmp(&history[5 * i + k], &f.history[5 * i + k], sizeof(Record)) == 0,
                            "inactive joint history");
                continue;
            }
            require(std::memcmp(&history[5 * i], &joints_expected.history[5 * i], sizeof(Record)) == 0,
                    "joint generation/endpoints/fracture");
            for (unsigned k = 1; k < 5; ++k) {
                auto v = fidgets::tests::unpack(history[5 * i + k]),
                     e = fidgets::tests::unpack(joints_expected.history[5 * i + k]);
                require(history[5 * i + k].w == 0, "joint history padding");
                for (unsigned d = 0; d < 3; ++d) {
                    require(std::isfinite(v[d]), "finite joint history");
                    // Penalty growth beta=1e6 magnifies FP32 constraint residual differences.
                    // Keep multiplier checks tight; allow 2% accumulated penalty drift.
                    const float tolerance =
                        k < 3 ? .002f + .003f * std::abs(e[d]) : .02f + .02f * std::abs(e[d]);
                    require(std::abs(v[d] - e[d]) < tolerance, "joint CPU multiplier/penalty history");
                    max_history_error = std::max(max_history_error, double(std::abs(v[d] - e[d])));
                    max_history_scaled =
                        std::max(max_history_scaled, double(std::abs(v[d] - e[d]) / (1 + std::abs(e[d]))));
                }
            }
        }
    }
    if (test_case == 1 || test_case == 26) {
        auto a = fidgets::tests::unpack(pose[0]), bpos = fidgets::tests::unpack(pose[1]),
             va = fidgets::tests::unpack(velocity[0]), vb = fidgets::tests::unpack(velocity[1]);
        require(a[0] > 0 && bpos[0] < 1.2f, "two-way joint contraction");
        for (unsigned k = 0; k < 3; ++k)
            require(std::abs(va[k] + vb[k]) < .002f, "joint pair linear momentum");
    }
    if (test_case == 3) {
        auto a = fidgets::tests::unpack(velocity[capacity]),
             bb = fidgets::tests::unpack(velocity[capacity + 1]);
        require(a[2] > 0 && bb[2] < 0 && std::abs(a[2] + bb[2]) < .002f, "two-way angular joint response");
    }
    if (test_case == 11)
        require(history[0].x == 2 && history[0].w == 0, "generation reuse resets old broken history");
    if (test_case == 13 || test_case == 14)
        require(history[0].w == 1, "joint fracture persists");
    if (test_case == 21)
        require(fidgets::tests::unpack(read(rigid_joints.working_state())[24])[0] > 0,
                "rejected step had staged joint history");
    std::printf("joint history max_abs=%g max_scaled=%g\n", max_history_error, max_history_scaled);
    std::printf("joints case=%u operation=%u steps=%u bodies=%u errors=%u passed\n", test_case, operation,
                f.steps, m.y, m.z);
}
#endif
