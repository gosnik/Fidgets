#pragma once
// Included in the graphics fixture's private namespace after shared resources.
bool solving_primal = false;
RigidPrimal rigid_primal;
Storage primal_properties, primal_forces, primal_step, primal_command;
sg_shader primal_load_shader{};
sg_pipeline primal_load_pipeline{};
fidgets::tests::PrimalCase primal_data;
std::vector<Record> primal_expected;

void run_primal() {
    primal_data = fidgets::tests::primal_case(test_case);
    const auto &f = primal_data;
    capacity = f.capacity;
    if (rigid_primal.capacity() != capacity)
        require(rigid_primal.setup(capacity), "rigid primal setup");
    if (!primal_load_shader.id) {
        const auto *desc = primal_fixture_load_shader_desc(sg_query_backend());
        primal_load_shader = sg_make_shader(desc);
        require(sg_query_shader_state(primal_load_shader) == SG_RESOURCESTATE_VALID, "primal load shader");
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = primal_load_shader;
        p.label = desc->label;
        primal_load_pipeline = sg_make_pipeline(&p);
        require(sg_query_pipeline_state(primal_load_pipeline) == SG_RESOURCESTATE_VALID,
                "primal load pipeline");
    }
    require(collider_current.setup(2 * capacity, "physics-state-fixture-collider-current", f.current.data()),
            "primal current");
    require(collider_previous.setup(2 * capacity, "physics-state-fixture-collider-previous", f.target.data()),
            "primal inertial target");
    require(primal_properties.setup(capacity, "physics-state-fixture-primal-properties", f.properties.data()),
            "primal properties");
    require(primal_forces.setup(7 * capacity, "physics-state-fixture-primal-forces", f.forces.data()),
            "primal force blocks");
    require(primal_step.setup(1, "physics-state-fixture-primal-step", &f.step), "primal step");
    initial_meta = {f.count, 0, f.initial_error, f.count};
    require(metadata.setup(1, "physics-state-fixture-meta", &initial_meta), "primal metadata");
    const Record command{test_case == 42 ? 1u : 0u, capacity, 0, 0}, zero{};
    require(primal_command.setup(1, "physics-state-fixture-primal-command", &command), "primal command");
    require(move_stats.setup(1, "physics-state-fixture-move-stats", &zero), "primal before state");
    if (test_case == 42 && operation == 2) {
        require(collider_bounds.setup({2, 2}), "primal chain bounds");
        require(broadphase.setup({2, 4, 16}), "primal chain broadphase");
        require(narrowphase.setup({2, 2, 4, 8}), "primal chain narrowphase");
        const Record proxies[] = {{0, 0, 0, 0}, {1, 1, 0, 0}},
                     shapes[] = {fidgets::tests::pack({.5f, 0, 0, 0}),
                                 fidgets::tests::pack({.5f, .5f, .5f, 0})},
                     filters[] = {{1, 0xffffffffu, 0, 0}, {1, 0xffffffffu, 0, 0}};
        require(collider_proxies.setup(2, "physics-state-fixture-collider-proxies", proxies),
                "primal chain proxies");
        require(collider_geometry.setup(2, "physics-state-fixture-collider-geometry", shapes),
                "primal chain shapes");
        require(bounds_filters.setup(2, "physics-state-fixture-bounds-filters", filters),
                "primal chain filters");
    }
    primal_expected =
        fidgets::tests::primal_reference(f, operation ? 2 : 1, test_case == 42 && operation == 2);
    if (test_case == 13 && operation == 0)
        std::printf("rigid primal workspace capacity=%u bytes=%llu\n", capacity,
                    static_cast<unsigned long long>(rigid_primal.resident_bytes()));
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computePrimalExpected = Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4));
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        primal_expected.data(), primal_expected.size());
#endif
    rigid_primal.solve(collider_current, collider_previous, primal_properties, primal_forces, primal_step,
                       metadata);
    if (operation == 2) {
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(primal_load_pipeline);
        sg_bindings b{};
        b.views[0] = collider_current.view();
        b.views[1] = primal_forces.view();
        b.views[2] = metadata.view();
        b.views[3] = move_stats.view();
        b.views[7] = primal_command.view();
        sg_apply_bindings(&b);
        sg_dispatch(1, 1, 1);
        sg_end_pass();
    }
    if (operation)
        rigid_primal.solve(collider_current, collider_previous, primal_properties, primal_forces, primal_step,
                           metadata);
    if (test_case == 42 && operation == 2) {
        auto bounds = collider_bounds.build(collider_proxies, collider_geometry, collider_current,
                                            collider_previous, metadata);
        const auto &pairs = broadphase.build(bounds.minimum, bounds.maximum, bounds_filters, metadata);
        generated_contacts =
            &narrowphase.build(collider_proxies, collider_geometry, collider_current, pairs, metadata);
    }
    bool rejected = false;
    try {
        rigid_primal.solve(collider_current, collider_current, primal_properties, primal_forces, primal_step,
                           metadata);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "rigid primal pose/target alias rejected");
}

#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_primal() {
    const auto &f = primal_data;
    const auto meta = read(metadata)[0];
    const auto actual = read(collider_current), diag = read(rigid_primal.diagnostics());
    require(meta.x == f.count && meta.w == f.count, "primal preserved metadata");
    require(meta.z == f.error, "primal error flags");
    require(meta.y == (f.error                             ? 0
                       : test_case == 42 && operation == 2 ? 1
                                                           : f.count),
            "primal valid count / contact chain count");
    unsigned flags = 0;
    for (auto d : diag)
        flags |= d.w;
    require(flags == f.error, "hierarchical primal diagnostics");
    if (f.error)
        require(std::memcmp(actual.data(), f.current.data(), actual.size() * sizeof(Record)) == 0,
                "failed primal batch preserves every pose bit");
    else
        for (unsigned i = 0; i < capacity; ++i) {
            const bool fixed = i >= f.count || fidgets::tests::unpack(f.properties[i])[0] == 0;
            if (fixed) {
                require(std::memcmp(&actual[i], &f.current[i], sizeof(Record)) == 0 &&
                            std::memcmp(&actual[capacity + i], &f.current[capacity + i], sizeof(Record)) == 0,
                        "fixed/inactive pose preserved");
                continue;
            }
            auto p = fidgets::tests::unpack(actual[i]), expected = fidgets::tests::unpack(primal_expected[i]);
            require(actual[i].w == f.current[i].w, "position reserved word");
            for (unsigned k = 0; k < 3; ++k)
                require(std::isfinite(p[k]) &&
                            std::abs(p[k] - expected[k]) <= 1e-5f + 5e-6f * std::abs(expected[k]),
                        "primal translation vs CPU AVBD stage");
            auto q = fidgets::tests::unpack(actual[capacity + i]),
                 eq = fidgets::tests::unpack(primal_expected[capacity + i]);
            double norm = 0, dot = 0;
            for (unsigned k = 0; k < 4; ++k) {
                norm += double(q[k]) * q[k];
                dot += double(q[k]) * eq[k];
            }
            require(std::abs(norm - 1) < 2e-5, "unit updated quaternion");
            for (unsigned k = 0; k < 4; ++k)
                require(std::isfinite(q[k]) && std::abs(q[k] - (dot < 0 ? -eq[k] : eq[k])) < 3e-5,
                        "primal angular update vs CPU AVBD stage");
            const auto d = fidgets::tests::unpack(diag[i]), step = fidgets::tests::unpack(f.step);
            require(d[0] <= step[3] && d[1] <= step[1] && d[2] <= step[2],
                    "accepted residual and correction budgets");
            if (test_case == 1 || test_case == 31)
                require(std::memcmp(&actual[capacity + i], &f.current[capacity + i], sizeof(Record)) == 0,
                        "exact rest orientation");
        }
    if (test_case == 42 && operation == 2) {
        auto p = fidgets::tests::unpack(actual[0]), q = fidgets::tests::unpack(actual[capacity]);
        require(std::abs(p[2] - .9f) < 1e-6 && q[1] > .014f && q[1] < .016f,
                "GPU off-centre load translates and rotates");
        require(read(move_stats)[0].x == fidgets::tests::pack({0, 0, 1, 0}).z, "resident pre-load position");
        const auto contacts = read(*generated_contacts);
        auto normal = fidgets::tests::unpack(contacts[3]);
        require(contacts[0].x == 0 && contacts[0].y == 1 && std::abs(normal[3] + .1f) < 1e-5,
                "primal pose feeds resident contact generation");
    }
    std::printf("primal case=%u operation=%u count=%u errors=%u passed\n", test_case, operation, meta.y,
                meta.z);
}
#endif
