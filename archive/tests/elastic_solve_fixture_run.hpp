#pragma once
bool elastic_running = false;
ElasticSolve elastic_solver;
Storage elastic_positions, elastic_velocities, elastic_settings, elastic_meta, elastic_frozen,
    elastic_command, elastic_surfaces, elastic_targets, elastic_dynamic_topology, elastic_dynamic_meta,
    elastic_static_surfaces, elastic_forces, elastic_stability;
sg_shader elastic_fixture_shaders[7]{};
sg_pipeline elastic_fixture_pipelines[7]{};
fidgets::tests::ElasticCase elastic_data;
std::vector<Record> elastic_expected, elastic_surface_expected;
void cleanup_elastic_fixture() {
    elastic_solver.shutdown();
    for (auto *s :
         {&elastic_positions, &elastic_velocities, &elastic_settings, &elastic_meta, &elastic_frozen,
          &elastic_command, &elastic_surfaces, &elastic_targets, &elastic_dynamic_topology,
          &elastic_dynamic_meta, &elastic_static_surfaces, &elastic_forces, &elastic_stability})
        s->shutdown();
    for (auto &p : elastic_fixture_pipelines) {
        if (p.id)
            sg_destroy_pipeline(p);
        p = {};
    }
    for (auto &s : elastic_fixture_shaders) {
        if (s.id)
            sg_destroy_shader(s);
        s = {};
    }
}
void elastic_fixture_dispatch(unsigned kernel, std::initializer_list<sg_view> views, unsigned count) {
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(elastic_fixture_pipelines[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
    sg_end_pass();
}
void run_elastic() {
    elastic_data = fidgets::tests::elastic_case(test_case, operation);
    const auto &f = elastic_data;
    require(elastic_solver.setup(f.description, f.iterations, f.target_nodes,
                                 f.dynamic_config.capacity ? f.static_surface_nodes : f.surface_nodes,
                                 f.dynamic_config, f.optional_target_begin),
            "global elastic setup");
    elastic_expected = fidgets::tests::elastic_reference(f, elastic_solver, elastic_surface_expected);
    capacity = f.positions.size();
    if (!f.surfaces.empty())
        require(elastic_surfaces.setup(f.surfaces.size(), "physics-state-fixture-elastic-surfaces",
                                       f.surfaces.data()),
                "elastic surface targets");
    if (!f.static_surfaces.empty())
        require(elastic_static_surfaces.setup(f.static_surfaces.size(),
                                              "physics-state-fixture-elastic-static-surfaces",
                                              f.static_surfaces.data()),
                "elastic static surface targets");
    if (!f.targets.empty())
        require(elastic_targets.setup(f.targets.size(), "physics-state-fixture-elastic-targets",
                                      f.targets.data()),
                "elastic point targets");
    require(elastic_positions.setup(capacity, "physics-state-fixture-elastic-positions", f.positions.data()),
            "elastic positions");
    require(
        elastic_velocities.setup(capacity, "physics-state-fixture-elastic-velocities", f.velocities.data()),
        "elastic velocities");
    require(elastic_settings.setup(2, "physics-state-fixture-elastic-settings", f.settings),
            "elastic settings");
    if (!f.forces.empty())
        require(elastic_forces.setup(capacity, "physics-state-fixture-elastic-forces", f.forces.data()),
                "Elastic force input");
    if (!f.stability.empty())
        require(
            elastic_stability.setup(capacity, "physics-state-fixture-elastic-stability", f.stability.data()),
            "Elastic explicit stability input");
    require(elastic_meta.setup(1, "physics-state-fixture-elastic-meta", &f.metadata), "elastic metadata");
    if (f.dynamic_config.capacity) {
        require(elastic_dynamic_topology.setup(f.dynamic_config.capacity,
                                               "physics-state-fixture-elastic-dynamic-topology",
                                               f.dynamic_topology.data()),
                "elastic dynamic topology");
        require(
            elastic_dynamic_meta.setup(1, "physics-state-fixture-elastic-dynamic-meta", &f.dynamic_metadata),
            "elastic dynamic metadata");
    }
    const Record command{f.inject, f.dynamic_change, 0, 0};
    require(elastic_command.setup(1, "physics-state-fixture-elastic-command", &command), "elastic injection");
    require(elastic_frozen.setup(2 * capacity + elastic_solver.history().count(),
                                 "physics-state-fixture-elastic-frozen"),
            "elastic checkpoint");
    if (!elastic_fixture_shaders[0].id) {
        const sg_shader_desc *descs[] = {elastic_snapshot_shader_desc(sg_query_backend()),
                                         elastic_inject_shader_desc(sg_query_backend()),
                                         elastic_toggle_shader_desc(sg_query_backend()),
                                         elastic_dynamic_edit_shader_desc(sg_query_backend()),
                                         elastic_dynamic_poison_shader_desc(sg_query_backend()),
                                         elastic_dynamic_refine_shader_desc(sg_query_backend()),
                                         elastic_stability_poison_shader_desc(sg_query_backend())};
        for (unsigned i = 0; i < 7; ++i) {
            elastic_fixture_shaders[i] = sg_make_shader(descs[i]);
            require(sg_query_shader_state(elastic_fixture_shaders[i]) == SG_RESOURCESTATE_VALID,
                    "elastic fixture shader");
            sg_pipeline_desc p{};
            p.compute = true;
            p.shader = elastic_fixture_shaders[i];
            p.label = descs[i]->label;
            elastic_fixture_pipelines[i] = sg_make_pipeline(&p);
        }
    }
    const ElasticInput in{elastic_positions, elastic_velocities, elastic_settings, elastic_meta};
    const DynamicSurfaceTargets dynamic{elastic_dynamic_topology, elastic_surfaces, elastic_dynamic_meta};
    const Storage *static_surface_values =
        f.dynamic_config.capacity ? (f.static_surfaces.empty() ? nullptr : &elastic_static_surfaces)
        : f.surfaces.empty()      ? nullptr
                                  : &elastic_surfaces;
    const auto rejects = [&](auto call) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "elastic invalid allocation/lifecycle rejected");
    };
    rejects([&] { elastic_solver.solve(in); });
    rejects([&] { elastic_solver.prepare_finish(in); });
    rejects([&] { elastic_solver.commit(in); });
    rejects([&] {
        elastic_solver.begin({elastic_positions, elastic_positions, elastic_settings, elastic_meta});
    });
    rejects([&] {
        elastic_solver.begin({elastic_solver.working(), elastic_velocities, elastic_settings, elastic_meta});
    });
    if (test_case == 0 && operation == 0) {
        ElasticSolve invalid;
        auto d = f.description;
        rejects([&] { invalid.setup(d, 0); });
        rejects([&] { invalid.setup(d, 257); });
        rejects([&] { invalid.setup(d, 12, {}, {{0, 0, 0}}); });
        rejects([&] { invalid.setup(d, 12, {}, {{0, 1, 2}}); });
        auto empty = d;
        empty.nodes.clear();
        rejects([&] { invalid.setup(empty); });
        auto large = d;
        large.nodes.resize(ElasticSolve::max_nodes + 1);
        rejects([&] { invalid.setup(large); });
        large = d;
        large.edges.resize(ElasticSolve::max_constraints + 1);
        rejects([&] { invalid.setup(large); });
        d.edges = {{0, 0}};
        rejects([&] { invalid.setup(d); });
        d = f.description;
        d.nodes[0].mass = -1;
        rejects([&] { invalid.setup(d); });
        d = f.description;
        d.collision = fidgets::physics::DeformableDesc::Collision::surface;
        rejects([&] { invalid.setup(d); });
        d = {};
        d.nodes.push_back({{}, {}, 1});
        for (unsigned i = 1; i <= 257; ++i) {
            d.nodes.push_back({{float(i), 0, 0}, {}, 1});
            d.edges.push_back({0, i});
        }
        rejects([&] { invalid.setup(d); });
    }
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeElasticExpected = Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 8));
            window.computeElasticSurfaceExpected =
                Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $3 * 4));
            window.__computeAudit.begin();
        },
        elastic_expected.data(), capacity, elastic_surface_expected.data(), elastic_surface_expected.size());
#endif
    for (unsigned step = 0; step < f.steps; ++step) {
        if (f.toggle_surface)
            elastic_fixture_dispatch(2, {elastic_surfaces.view()}, (f.surface_nodes.size() + 127) / 128);
        if (f.dynamic_change)
            elastic_fixture_dispatch(
                3, {elastic_dynamic_topology.view(), elastic_dynamic_meta.view(), elastic_command.view()},
                (f.dynamic_config.capacity + 127) / 128);
        if (step == 0 || (f.inject && step == (f.inject == 4 ? 1u : 2u)))
            elastic_fixture_dispatch(0,
                                     {elastic_positions.view(), elastic_velocities.view(),
                                      elastic_solver.history().view(), elastic_frozen.view()},
                                     (std::max(capacity, elastic_solver.history().count()) + 127) / 128);
        if (f.inject == 3 && step == 2)
            elastic_fixture_dispatch(4, {elastic_dynamic_topology.view(), elastic_dynamic_meta.view()}, 1);
        if (step == 0) {
            rejects([&] { elastic_solver.begin(in, &elastic_positions); });
            rejects([&] { elastic_solver.begin(in, &elastic_solver.working()); });
        }
        if (f.inject == 5 && step == 2)
            elastic_fixture_dispatch(6, {elastic_stability.view()}, 1);
        if (step == 0 && !f.stability.empty()) {
            rejects([&] { elastic_solver.begin(in, nullptr, &elastic_stability); });
            rejects([&] { elastic_solver.begin(in, &elastic_forces, &elastic_forces); });
            rejects([&] { elastic_solver.begin(in, &elastic_forces, &elastic_positions); });
            rejects([&] { elastic_solver.begin(in, &elastic_forces, &elastic_solver.working()); });
            rejects([&] { elastic_solver.begin(in, &elastic_forces, &elastic_settings); });
        }
        elastic_solver.begin(in, f.forces.empty() ? nullptr : &elastic_forces,
                             f.stability.empty() ? nullptr : &elastic_stability);
        if (step == 0) {
            rejects([&] { elastic_solver.begin(in); });
            rejects([&] { elastic_solver.prepare_finish(in); });
            rejects([&] { elastic_solver.commit(in); });
            if (f.dynamic_config.capacity) {
                DynamicSurfaceTargets alias{elastic_dynamic_topology, elastic_surfaces, elastic_meta};
                rejects([&] { elastic_solver.solve(in, nullptr, nullptr, &alias); });
                DynamicSurfaceTargets workspace{elastic_dynamic_topology, elastic_surfaces,
                                                elastic_solver.dynamic_surface_schedule().diagnostics()};
                rejects([&] { elastic_solver.solve(in, nullptr, nullptr, &workspace); });
                if (f.target_nodes.empty()) {
                    DynamicSurfaceTargets history_alias{elastic_solver.history(), elastic_surfaces,
                                                        elastic_dynamic_meta};
                    rejects([&] { elastic_solver.solve(in, nullptr, nullptr, &history_alias); });
                }
            }
            if (!f.surfaces.empty()) {
                rejects([&] { elastic_solver.solve(in); });
                rejects([&] { elastic_solver.solve(in, nullptr, &elastic_positions); });
            }
        }
        for (unsigned repeat = 0; repeat < f.repeats; ++repeat) {
            elastic_solver.solve(in, f.targets.empty() ? nullptr : &elastic_targets, static_surface_values,
                                 f.dynamic_config.capacity ? &dynamic : nullptr);
            if (f.dynamic_config.capacity && step == 0 && repeat == 0) {
                DynamicSurfaceTargets replacement{elastic_dynamic_topology, elastic_surfaces,
                                                  elastic_command};
                rejects([&] {
                    elastic_solver.solve(in, f.targets.empty() ? nullptr : &elastic_targets,
                                         static_surface_values, &replacement);
                });
            }
            if (test_case == 65 && step == 0 && repeat == 0)
                elastic_fixture_dispatch(5, {elastic_surfaces.view()}, 1);
            if (f.inject == 4 && step == 0 && repeat == 0)
                elastic_fixture_dispatch(4, {elastic_dynamic_topology.view(), elastic_dynamic_meta.view()},
                                         1);
        }
        if (f.inject == 2 && step == 2)
            elastic_fixture_dispatch(
                1, {elastic_meta.view(), elastic_solver.working().view(), elastic_command.view()}, 1);
        elastic_solver.prepare_finish(in);
        if (f.inject == 1 && step == 2)
            elastic_fixture_dispatch(
                1, {elastic_meta.view(), elastic_solver.working().view(), elastic_command.view()}, 1);
        elastic_solver.commit(in);
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_elastic() {
    const auto &f = elastic_data;
    const auto m = read(elastic_meta)[0];
    if (test_case == 87) {
        const double k = fidgets::tests::unpack(read(elastic_stability).back())[0];
        const double dt = f.dt, limit = f.stability_limit;
        require(dt * std::sqrt(k) < limit && dt * std::sqrt(2 * k) > limit,
                "Each stiffness half is safe, combined stiffness is unsafe");
    }
    if (m.z != f.error)
        std::fprintf(stderr, "elastic error=%u expected=%u\n", m.z, f.error);
    require(m.x == f.metadata.x && m.y == (f.error ? 0u : capacity) && m.z == f.error && m.w == f.metadata.w,
            "elastic shared acceptance metadata");
    const auto p = read(elastic_positions), v = read(elastic_velocities), h = read(elastic_solver.history());
    const auto frozen = read(elastic_frozen);
    float max_position_error = 0, max_velocity_error = 0;
    const auto same = [](Record a, Record b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; };
    for (unsigned i = 0; i < capacity; ++i) {
        if (f.error) {
            require(same(p[i], frozen[i]), "failed elastic interval holds exact positions/masses");
            require(same(v[i], frozen[capacity + i]), "failed elastic interval holds exact velocities");
        }
        if (!f.accepted)
            continue;
        const auto a = fidgets::tests::unpack(p[i]), b = fidgets::tests::unpack(elastic_expected[i]),
                   va = fidgets::tests::unpack(v[i]),
                   vb = fidgets::tests::unpack(elastic_expected[capacity + i]);
        require(p[i].w == elastic_expected[i].w && v[i].w == f.velocities[i].w,
                "elastic node metadata preserved");
        if (f.description.nodes[i].mass == 0)
            require(same(p[i], f.positions[i]), "fixed elastic support remains bit-exact");
        for (unsigned k = 0; k < 3; ++k) {
            max_position_error = std::max(max_position_error, std::abs(a[k] - b[k]));
            max_velocity_error = std::max(max_velocity_error, std::abs(va[k] - vb[k]));
            if (!(std::abs(a[k] - b[k]) < .0005f + 5e-6f * std::abs(b[k])) ||
                !(std::abs(va[k] - vb[k]) < .008f + .01f * std::abs(vb[k])))
                std::fprintf(stderr,
                             "elastic node=%u axis=%u position=%g expected=%g velocity=%g expected=%g\n", i,
                             k, a[k], b[k], va[k], vb[k]);
            require(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < .0005f + 5e-6f * std::abs(b[k]),
                    "global colored XPBD matches CPU positions");
            require(std::isfinite(va[k]) && std::abs(va[k] - vb[k]) < .008f + .01f * std::abs(vb[k]),
                    "global colored XPBD matches CPU velocities");
        }
    }
    for (unsigned i = 0; i < h.size(); ++i) {
        if (f.error)
            require(same(h[i], frozen[2 * capacity + i]), "failed elastic interval holds exact history");
        require(std::isfinite(fidgets::tests::unpack(h[i])[0]), "finite elastic history");
    }
    const auto surface_offset = h.size() - elastic_surface_expected.size();
    for (unsigned i = 0; i < elastic_surface_expected.size(); ++i) {
        const auto actual = fidgets::tests::unpack(h[surface_offset + i]),
                   expected = fidgets::tests::unpack(elastic_surface_expected[i]);
        require(actual[0] >= 0, "surface normal multiplier is unilateral");
        for (unsigned k = 0; k < 4; ++k)
            require(std::isfinite(actual[k]) && std::abs(actual[k] - expected[k]) < 2e-6f,
                    "surface normal/friction multipliers match CPU");
        if (test_case == 28 || test_case == 34 || test_case == 47 || test_case == 64)
            require(same(h[surface_offset + i], Record{}), "separating/inactive surface applies no force");
        if (test_case == 31 || test_case == 44) {
            const float tangent =
                std::sqrt(actual[1] * actual[1] + actual[2] * actual[2] + actual[3] * actual[3]);
            require(tangent <= .00002001f, "surface sliding obeys the supplied friction disk");
            if (operation == 0)
                require(tangent > .0000199f, "sliding reaches the friction disk boundary");
        }
    }
    if (f.inject && f.error)
        require(std::any_of(h.begin(), h.end(), [](Record value) { return (value.x & 0x7fffffffu) != 0; }),
                "late rejection retains nonzero previously accepted multipliers");
    if (test_case == 3) {
        const auto a = fidgets::tests::unpack(v[0]), b = fidgets::tests::unpack(v[1]);
        for (unsigned k = 0; k < 3; ++k)
            require(std::abs(.5f * a[k] + 2 * b[k]) < 3e-5f, "internal edge conserves momentum");
    }
    std::printf("elastic case=%u operation=%u nodes=%u edges=%zu tets=%zu errors=%u max-position=%g "
                "max-velocity=%g passed\n",
                test_case, operation, capacity, f.description.edges.size(), f.description.tetrahedra.size(),
                m.z, max_position_error, max_velocity_error);
}
#endif
