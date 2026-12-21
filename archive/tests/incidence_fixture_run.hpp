#pragma once
bool incidence_running = false;
IncidenceSchedule incidence_schedule;
Storage ic_nodes, ic_topology, ic_meta, ic_stats, ic_command;
sg_shader ic_shader{};
sg_pipeline ic_pipeline{};
fidgets::tests::IncidenceCase ic_data;
fidgets::tests::ScheduleReference ic_expected, ic_before;
unsigned ic_before_error = 0;
const Storage *ic_colors = nullptr, *ic_incidence = nullptr, *ic_ranges = nullptr;
void cleanup_incidence() {
    incidence_schedule.shutdown();
    for (auto *s : {&ic_nodes, &ic_topology, &ic_meta, &ic_stats, &ic_command})
        s->shutdown();
    if (ic_pipeline.id)
        sg_destroy_pipeline(ic_pipeline);
    if (ic_shader.id)
        sg_destroy_shader(ic_shader);
    ic_pipeline = {};
    ic_shader = {};
    ic_colors = ic_incidence = ic_ranges = nullptr;
}
void run_incidence() {
    cleanup_incidence();
    const auto initial = fidgets::tests::incidence_case(test_case);
    ic_data = fidgets::tests::incidence_case(test_case, operation == 2);
    const auto &f = ic_data;
    ic_expected = fidgets::tests::incidence_reference(f);
    ic_before = fidgets::tests::incidence_reference(initial);
    ic_before_error = initial.error;
    require(incidence_schedule.setup(f.config), "incidence schedule setup");
    require(ic_nodes.setup(initial.vertices.size(), "physics-state-fixture-incidence-nodes",
                           initial.vertices.data()),
            "incidence nodes");
    require(ic_topology.setup(initial.topology.size(), "physics-state-fixture-incidence-topology",
                              initial.topology.data()),
            "incidence topology");
    const Record meta{initial.nodes, initial.count, initial.initial_error, 0x87654321}, zero{},
        command{operation == 2 ? test_case : 0u, 0, 0, 0};
    require(ic_meta.setup(1, "physics-state-fixture-incidence-meta", &meta), "incidence metadata");
    require(ic_stats.setup(1, "physics-state-fixture-incidence-stats", &zero), "incidence statistics");
    require(ic_command.setup(1, "physics-state-fixture-incidence-command", &command),
            "incidence fixture command");
    ic_shader = sg_make_shader(incidence_fixture_update_shader_desc(sg_query_backend()));
    require(sg_query_shader_state(ic_shader) == SG_RESOURCESTATE_VALID, "incidence fixture shader");
    sg_pipeline_desc desc{};
    desc.compute = true;
    desc.shader = ic_shader;
    desc.label = "incidence-fixture-update";
    ic_pipeline = sg_make_pipeline(&desc);
    require(sg_query_pipeline_state(ic_pipeline) == SG_RESOURCESTATE_VALID, "incidence fixture pipeline");
    if (test_case == 0 && operation == 0) {
        IncidenceSchedule invalid;
        require(!invalid.setup({0, 1}) && !invalid.setup({1, 0}) &&
                    !invalid.setup({IncidenceSchedule::max_nodes + 1, 1}) &&
                    !invalid.setup({1, IncidenceSchedule::max_constraints + 1}) &&
                    !invalid.setup({1, 1, 257}) && !invalid.setup({1, 1, 64, 0}) &&
                    !invalid.setup({1, 1, 64, 257}) && !invalid.setup({1, 1, 64, 64, 0}),
                "incidence invalid budgets");
    }
    bool rejected = false;
    try {
        incidence_schedule.build(ic_nodes, ic_topology, incidence_schedule.diagnostics());
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "incidence workspace metadata alias rejected");
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeIncidenceExpected = ({
                colors : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4)),
                incidence : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $3 * 4)),
                ranges : Array.from(HEAPU32.subarray($4 >>> 2, ($4 >>> 2) + $5 * 8)),
                colorCount : $6,
                writable : $7,
                rounds : $8
            });
            window.computeIncidenceConfig = ({
                nodeCapacity : $5,
                constraintCapacity : $1,
                nodes : $9,
                count : $10,
                error : $11,
                beforeColors : $12,
                beforeError : $13
            });
            window.__computeAudit.begin();
        },
        ic_expected.colors.data(), f.config.constraint_capacity, ic_expected.adjacency.data(),
        ic_expected.adjacency.size(), ic_expected.ranges.data(), f.config.node_capacity,
        ic_expected.color_count, ic_expected.writable, ic_expected.rounds, f.nodes, f.count, f.error,
        ic_before.color_count, ic_before_error);
#endif
    const auto capture = [](IncidenceScheduleResult r) {
        ic_colors = &r.colors;
        ic_incidence = &r.incidence;
        ic_ranges = &r.ranges;
    };
    capture(incidence_schedule.build(ic_nodes, ic_topology, ic_meta));
    if (operation) {
        sg_pass pass{};
        pass.compute = true;
        sg_begin_pass(&pass);
        sg_apply_pipeline(ic_pipeline);
        sg_bindings bindings{};
        bindings.views[0] = ic_topology.view();
        bindings.views[1] = ic_nodes.view();
        bindings.views[2] = ic_meta.view();
        bindings.views[3] = incidence_schedule.diagnostics().view();
        bindings.views[4] = ic_stats.view();
        bindings.views[7] = ic_command.view();
        sg_apply_bindings(&bindings);
        sg_dispatch((f.config.constraint_capacity + 127) / 128, 1, 1);
        sg_end_pass();
        const auto color_id = ic_colors->buffer().id, incidence_id = ic_incidence->buffer().id;
        capture(incidence_schedule.build(ic_nodes, ic_topology, ic_meta));
        require(ic_colors->buffer().id == color_id && ic_incidence->buffer().id == incidence_id,
                "incidence rebuild retains workspaces");
    }
    // Test borrowed aliases with capacity-compatible argument positions.
    if (f.config.node_capacity == f.config.constraint_capacity) {
        rejected = false;
        try {
            incidence_schedule.build(*ic_colors, ic_topology, ic_meta);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "incidence color alias rejected");
    }
    if (test_case == 7) {
        rejected = false;
        try {
            incidence_schedule.build(*ic_incidence, ic_topology, ic_meta);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "incidence sorted workspace alias rejected");
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_incidence() {
    const auto &f = ic_data;
    const auto m = read(ic_meta)[0], d = read(incidence_schedule.diagnostics())[0];
    if (m.z != f.error)
        std::fprintf(stderr, "incidence error=%u expected=%u\n", m.z, f.error);
    require(m.x == f.nodes && m.w == 0x87654321 && m.z == f.error &&
                m.y == (f.error ? 0 : ic_expected.color_count),
            "incidence published metadata");
    require(d.x == f.count && d.w == f.error, "incidence count and errors");
    if (!f.error) {
        const auto colors = read(*ic_colors), arcs = read(*ic_incidence), ranges = read(*ic_ranges),
                   nodes = read(ic_nodes), topology = read(ic_topology);
        require(d.y == ic_expected.writable && d.z == ic_expected.rounds,
                "incidence writable count and rounds");
        require(std::memcmp(colors.data(), ic_expected.colors.data(), colors.size() * sizeof(Record)) == 0,
                "incidence colors match sequential priority oracle");
        require(std::memcmp(ranges.data(), ic_expected.ranges.data(), ranges.size() * sizeof(Record)) == 0,
                "incidence ranges match CPU");
        if (f.count)
            require(std::memcmp(arcs.data(), ic_expected.adjacency.data(), 4 * f.count * sizeof(Record)) == 0,
                    "stable incidence records match CPU");
        unsigned visited = 0, expected_visits = 0;
        for (unsigned n = 0; n < f.config.node_capacity; ++n) {
            unsigned start = ranges[n].x, end = ranges[f.config.node_capacity + n].x;
            require(start <= end && end <= 4 * f.count, "bounded incidence range");
            bool used[256]{};
            if (n >= f.nodes || nodes[n].x == 0)
                require(start == 0 && end == 0, "fixed and inactive nodes have no write incidence");
            for (unsigned j = start; j < end; ++j) {
                auto arc = arcs[j];
                require(arc.x == n && arc.y < f.count && arc.z < 4 && arc.w == 0,
                        "incidence range ownership");
                auto t = topology[arc.y];
                const unsigned ids[] = {t.x, t.y, t.z, t.w};
                require(ids[arc.z] == n, "incidence reconstructs GPU topology");
                const unsigned color = colors[arc.y].x;
                require(color < f.config.max_colors && !used[color],
                        "no shared writable node within a color");
                used[color] = true;
                ++visited;
            }
        }
        for (unsigned i = 0; i < f.count; ++i) {
            auto t = topology[i];
            const unsigned ids[] = {t.x, t.y, t.z, t.w};
            bool writable = false;
            for (auto n : ids)
                if (n != 0xffffffffu && nodes[n].x) {
                    writable = true;
                    ++expected_visits;
                }
            require(colors[i].y == unsigned(writable) && (writable || colors[i].x == 0xffffffffu),
                    "empty/fixed constraint mask");
        }
        require(visited == expected_visits, "each writable incidence is represented once");
    }
    if (operation) {
        const auto stats = read(ic_stats)[0];
        require(stats.x == ic_before.color_count && stats.y == ic_before_error,
                "device graph rebuild statistics");
    }
    if (operation == 2 && (test_case == 28 || test_case == 29 || test_case == 31))
        require(m.y > ic_before.color_count, "device topology edit changes coloring");
    std::printf("incidence case=%u operation=%u colors=%u rounds=%u errors=%u passed\n", test_case, operation,
                m.y, d.z, m.z);
}
#endif
