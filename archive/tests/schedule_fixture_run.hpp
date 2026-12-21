#pragma once
bool scheduling = false;
ConstraintSchedule constraint_schedule;
Storage schedule_vertices, schedule_edges, schedule_command;
sg_shader schedule_update_shader{};
sg_pipeline schedule_update_pipeline{};
fidgets::tests::ScheduleCase schedule_data;
fidgets::tests::ScheduleReference schedule_expected;
fidgets::tests::IntegrationCase schedule_physics;
const Storage *schedule_colors = nullptr, *schedule_adjacency = nullptr, *schedule_ranges = nullptr;
void run_schedule() {
    auto initial = fidgets::tests::schedule_case(test_case);
    schedule_data = fidgets::tests::schedule_case(test_case, test_case == 30 && operation == 2);
    const auto &f = schedule_data;
    capacity = f.config.vertex_capacity;
    auto old = constraint_schedule.config();
    if (old.vertex_capacity != f.config.vertex_capacity || old.edge_capacity != f.config.edge_capacity ||
        old.max_colors != f.config.max_colors || old.max_rounds != f.config.max_rounds)
        require(constraint_schedule.setup(f.config), "schedule setup");
    if (!schedule_update_shader.id) {
        const auto *desc = schedule_fixture_update_shader_desc(sg_query_backend());
        schedule_update_shader = sg_make_shader(desc);
        require(sg_query_shader_state(schedule_update_shader) == SG_RESOURCESTATE_VALID,
                "schedule producer shader");
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = schedule_update_shader;
        p.label = desc->label;
        schedule_update_pipeline = sg_make_pipeline(&p);
        require(sg_query_pipeline_state(schedule_update_pipeline) == SG_RESOURCESTATE_VALID,
                "schedule producer pipeline");
    }
    require(
        schedule_vertices.setup(capacity, "physics-state-fixture-schedule-vertices", initial.vertices.data()),
        "schedule vertices");
    require(schedule_edges.setup(f.config.edge_capacity, "physics-state-fixture-schedule-edges",
                                 initial.edges.data()),
            "schedule edges");
    initial_meta = {initial.count, initial.edge_count, initial.initial_error, 0x12345678};
    require(metadata.setup(1, "physics-state-fixture-meta", &initial_meta), "schedule metadata");
    const Record command{test_case == 32                     ? 2u
                         : test_case == 30 && operation == 2 ? 1u
                                                             : 0u,
                         f.count, f.edge_count, test_case == 32 ? 1u : 0u},
        zero{};
    require(schedule_command.setup(1, "physics-state-fixture-schedule-command", &command),
            "schedule command");
    require(move_stats.setup(1, "physics-state-fixture-move-stats", &zero), "schedule stats");
    if (test_case == 32) {
        schedule_physics = fidgets::tests::integration_case(1, 0);
        auto &b = schedule_physics;
        b.capacity = b.count = 2;
        b.pose = {fidgets::tests::pack({0, 0, 0, 0}), fidgets::tests::pack({1, 0, 0, 0}),
                  fidgets::tests::pack({0, 0, 0, 1}), fidgets::tests::pack({0, 0, 0, 1})};
        b.velocity.assign(6, {});
        b.velocity[0].w = b.velocity[1].w = 1;
        b.properties.assign(2, fidgets::tests::pack({1, 1, 1, 1}));
        b.forces.assign(14, {});
        b.forces[10].w = fidgets::tests::pack({10, 0, 0, 0}).x;
        if (rigid_integration.capacity() != 2)
            require(rigid_integration.setup(2), "schedule transaction integration");
        if (rigid_primal.capacity() != 2)
            require(rigid_primal.setup(2), "schedule transaction primal");
        require(collider_current.setup(4, "physics-state-fixture-collider-current", b.pose.data()),
                "schedule transaction poses");
        require(
            integration_velocity.setup(6, "physics-state-fixture-integration-velocity", b.velocity.data()),
            "schedule transaction velocities");
        require(primal_properties.setup(2, "physics-state-fixture-primal-properties", b.properties.data()),
                "schedule transaction properties");
        require(primal_forces.setup(14, "physics-state-fixture-primal-forces", b.forces.data()),
                "schedule transaction forces");
        require(primal_step.setup(1, "physics-state-fixture-primal-step", &b.primal_step),
                "schedule transaction primal step");
        require(integration_settings.setup(2, "physics-state-fixture-integration-settings", b.settings),
                "schedule transaction settings");
#if defined(__EMSCRIPTEN__)
        EM_ASM(
            {
                window.computeSchedulePhysicsInitial = ({
                    pose : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + 16)),
                    velocity : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + 24))
                });
            },
            b.pose.data(), b.velocity.data());
#endif
    }
    schedule_expected = fidgets::tests::schedule_reference(f);
    if (test_case == 11 && operation == 0)
        std::printf("schedule workspace vertices=%u edges=%u bytes=%llu\n", capacity, f.config.edge_capacity,
                    static_cast<unsigned long long>(constraint_schedule.resident_bytes()));
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeScheduleExpected = ({
                colors : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4)),
                adjacency : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $3 * 4)),
                ranges : Array.from(HEAPU32.subarray($4 >>> 2, ($4 >>> 2) + $1 * 8)),
                colorCount : $5,
                writable : $6,
                rounds : $7
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        schedule_expected.colors.data(), capacity, schedule_expected.adjacency.data(),
        schedule_expected.adjacency.size(), schedule_expected.ranges.data(), schedule_expected.color_count,
        schedule_expected.writable, schedule_expected.rounds);
#endif
    const auto capture = [&](ScheduleResult result) {
        schedule_colors = &result.colors;
        schedule_adjacency = &result.adjacency;
        schedule_ranges = &result.ranges;
    };
    const auto update = [&] {
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(schedule_update_pipeline);
        sg_bindings b{};
        b.views[0] = schedule_edges.view();
        b.views[1] = metadata.view();
        b.views[2] = constraint_schedule.diagnostics().view();
        b.views[3] = move_stats.view();
        b.views[4] = test_case == 32 ? rigid_integration.working().view() : schedule_vertices.view();
        b.views[7] = schedule_command.view();
        sg_apply_bindings(&b);
        sg_dispatch((f.config.edge_capacity + 127) / 128, 1, 1);
        sg_end_pass();
    };
    if (test_case == 32) {
        rigid_integration.begin(collider_current, integration_velocity, primal_properties,
                                integration_settings, metadata);
        for (unsigned k = 0; k < 2; ++k)
            rigid_primal.solve(rigid_integration.working(), rigid_integration.target(), primal_properties,
                               primal_forces, primal_step, metadata);
        update();
    }
    capture(constraint_schedule.build(schedule_vertices, schedule_edges, metadata));
    if (operation) {
        update();
        capture(constraint_schedule.build(schedule_vertices, schedule_edges, metadata));
    }
    if (test_case == 32)
        rigid_integration.finish(collider_current, integration_velocity, primal_properties,
                                 integration_settings, metadata);
    bool rejected = false;
    try {
        constraint_schedule.build(*schedule_colors, schedule_edges, metadata);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "borrowed schedule colors cannot be reused as input");
    if (test_case == 12) {
        rejected = false;
        try {
            constraint_schedule.build(*schedule_adjacency, schedule_edges, metadata);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "borrowed sorted adjacency cannot alias input");
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_schedule() {
    const auto &f = schedule_data;
    auto meta = read(metadata)[0], diag = read(constraint_schedule.diagnostics())[0];
    if (meta.z != f.error)
        std::fprintf(stderr, "schedule actual error=%u expected=%u\n", meta.z, f.error);
    require(meta.x == f.count && meta.w == 0x12345678 && meta.z == f.error &&
                meta.y == (f.error ? 0 : schedule_expected.color_count),
            "schedule metadata");
    require(diag.x == f.edge_count && diag.w == f.error, "schedule input count / errors");
    if (!f.error) {
        auto colors = read(*schedule_colors), adjacency = read(*schedule_adjacency),
             ranges = read(*schedule_ranges);
        require(diag.y == schedule_expected.writable && diag.z == schedule_expected.rounds,
                "schedule device counts");
        require(std::memcmp(colors.data(), schedule_expected.colors.data(), capacity * sizeof(Record)) == 0,
                "greedy schedule vs sequential CPU ordering");
        require(std::memcmp(ranges.data(), schedule_expected.ranges.data(), 2 * capacity * sizeof(Record)) ==
                    0,
                "schedule adjacency ranges");
        if (f.edge_count)
            require(std::memcmp(adjacency.data(), schedule_expected.adjacency.data(),
                                2 * f.edge_count * sizeof(Record)) == 0,
                    "stable directed adjacency");
        for (unsigned i = 0; i < f.edge_count; ++i) {
            auto e = f.edges[i];
            if (f.vertices[e.x].x && f.vertices[e.y].x)
                require(colors[e.x].x != colors[e.y].x, "no edge within a writable color");
        }
        for (unsigned i = f.count; i < capacity; ++i)
            require(colors[i].x == 0xffffffffu && colors[i].y == 0, "inactive schedule padding");
    }
    if (operation) {
        const auto stats = read(move_stats)[0];
        require(stats.x == (f.error           ? 0
                            : test_case == 30 ? 1
                                              : schedule_expected.color_count) &&
                    stats.y == f.error,
                "resident graph rebuild stats");
    }
    if (test_case == 32) {
        const auto pose = read(collider_current), velocity = read(integration_velocity),
                   stats = read(move_stats);
        require(std::memcmp(pose.data(), schedule_physics.pose.data(), 4 * sizeof(Record)) == 0,
                "schedule failure holds original rigid poses");
        require(std::memcmp(velocity.data(), schedule_physics.velocity.data(), 6 * sizeof(Record)) == 0,
                "schedule failure holds original rigid velocities");
        const auto before = fidgets::tests::unpack(stats[0]);
        require(before[2] < -.0009f, "device probe saw solved motion before schedule rejection");
    }
    if (test_case == 30 && operation == 2)
        require(meta.y > 1 && f.edge_count == 128, "GPU edge edit changes conflict schedule");
    std::printf("schedule case=%u operation=%u colors=%u rounds=%u errors=%u passed\n", test_case, operation,
                meta.y, diag.z, meta.z);
}
#endif
