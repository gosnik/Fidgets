#pragma once
bool solving_contacts = false;
RigidContacts rigid_contacts;
Storage contacts_input, contacts_settings;
fidgets::tests::ContactsCase contacts_data;
fidgets::tests::ContactsReference contacts_expected;
const Storage *contacts_cache_source = nullptr;
void run_contacts() {
    contacts_data = fidgets::tests::contacts_case(test_case, operation);
    const auto &f = contacts_data;
    const auto &b = f.bodies;
    auto cfg = f.graph.config;
    capacity = b.capacity;
    require(rigid_contacts.setup({capacity, cfg.edge_capacity, cfg.max_colors}), "contact solver setup");
    auto old = constraint_schedule.config();
    if (old.vertex_capacity != cfg.vertex_capacity || old.edge_capacity != cfg.edge_capacity ||
        old.max_colors != cfg.max_colors || old.max_rounds != cfg.max_rounds)
        require(constraint_schedule.setup(cfg), "contact graph setup");
    if (rigid_primal.capacity() != capacity)
        require(rigid_primal.setup(capacity), "contact primal setup");
    if (rigid_integration.capacity() != capacity)
        require(rigid_integration.setup(capacity), "contact integration setup");
    require(collider_current.setup(2 * capacity, "physics-state-fixture-collider-current", b.pose.data()),
            "contact poses");
    require(integration_velocity.setup(3 * capacity, "physics-state-fixture-integration-velocity",
                                       b.velocity.data()),
            "contact velocity");
    require(primal_properties.setup(capacity, "physics-state-fixture-primal-properties", b.properties.data()),
            "contact properties");
    require(integration_settings.setup(2, "physics-state-fixture-integration-settings", b.settings),
            "contact integration settings");
    require(primal_step.setup(1, "physics-state-fixture-primal-step", &b.primal_step),
            "contact primal settings");
    require(
        contacts_input.setup(11 * cfg.edge_capacity, "physics-state-fixture-contacts-input", f.cache.data()),
        "contact initial cache");
    require(contacts_settings.setup(1, "physics-state-fixture-contacts-settings", &f.settings),
            "contact solver settings");
    require(
        schedule_vertices.setup(capacity, "physics-state-fixture-schedule-vertices", f.graph.vertices.data()),
        "contact graph vertices");
    require(
        schedule_edges.setup(cfg.edge_capacity, "physics-state-fixture-schedule-edges", f.graph.edges.data()),
        "contact graph edges");
    const Record gm{b.count, f.graph.edge_count, 0, 0x12345678},
        m{b.count, 0, test_case == 23 ? 1048576u : 0u, 0x12345678};
    require(joints_schedule_meta.setup(1, "physics-state-fixture-joint-schedule-meta", &gm),
            "contact graph metadata");
    require(metadata.setup(1, "physics-state-fixture-meta", &m), "contact physics metadata");
    if (f.pipeline) {
        require(contact_cache.setup({capacity, capacity, cfg.edge_capacity}), "contact chain cache");
        require(collider_bounds.setup({capacity, capacity}), "contact chain bounds");
        require(broadphase.setup({capacity, cfg.edge_capacity, 4096}), "contact chain broadphase");
        require(narrowphase.setup({capacity, capacity, cfg.edge_capacity, cfg.edge_capacity}),
                "contact chain narrowphase");
        std::vector<Record> proxies(capacity), owners(capacity),
            geometry(capacity, fidgets::tests::pack({.5f, 0, 0, .005f})),
            materials(capacity, fidgets::tests::pack({.5f, .005f, 0, 0})), filters(capacity, {1, ~0u, 0, 0});
        for (unsigned i = 0; i < capacity; ++i) {
            proxies[i] = {0, i, 0, 0};
            owners[i] = {i, 1, 1, 0};
        }
        if (f.sphere_floor) {
            proxies[0].x = 1;
            owners[0].w = 1;
            geometry[0] = fidgets::tests::pack({100, 100, .5f, .005f});
        }
        require(collider_proxies.setup(capacity, "physics-state-fixture-collider-proxies", proxies.data()),
                "contact chain proxies");
        require(collider_geometry.setup(capacity, "physics-state-fixture-collider-geometry", geometry.data()),
                "contact chain geometry");
        require(
            collider_previous.setup(2 * capacity, "physics-state-fixture-collider-previous", b.pose.data()),
            "contact chain previous poses");
        require(bounds_filters.setup(capacity, "physics-state-fixture-bounds-filters", filters.data()),
                "contact chain filters");
        require(cache_owners.setup(capacity, "physics-state-fixture-cache-owners", owners.data()),
                "contact chain owners");
        require(cache_materials.setup(capacity, "physics-state-fixture-cache-materials", materials.data()),
                "contact chain materials");
        const Record cm{b.count, 0, 0, b.count}, settings = fidgets::tests::pack({.08f, .5f, 0, 0});
        require(cache_collision_meta.setup(1, "physics-state-fixture-cache-collision-meta", &cm),
                "contact chain collision metadata");
        require(cache_settings.setup(1, "physics-state-fixture-cache-settings", &settings),
                "contact chain matching settings");
    }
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
    contacts_expected = fidgets::tests::contacts_reference(f);
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeContactsExpected = ({
                pose : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $3 * 8)),
                velocity : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + $3 * 12)),
                cache : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $4 * 44))
            });
            window.computeContactsInitial = ({
                pose : Array.from(HEAPU32.subarray($5 >>> 2, ($5 >>> 2) + $3 * 8)),
                velocity : Array.from(HEAPU32.subarray($6 >>> 2, ($6 >>> 2) + $3 * 12)),
                cache : Array.from(HEAPU32.subarray($7 >>> 2, ($7 >>> 2) + $4 * 44))
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        contacts_expected.pose.data(), contacts_expected.velocity.data(), contacts_expected.cache.data(),
        capacity, cfg.edge_capacity, b.pose.data(), b.velocity.data(), f.cache.data());
#endif
    for (unsigned frame = 0; frame < f.steps; ++frame) {
        contacts_cache_source = &contacts_input;
        const Storage *edges = &schedule_edges, *graph_metadata = &joints_schedule_meta;
        if (f.pipeline) {
            auto bounds = collider_bounds.build(collider_proxies, collider_geometry, collider_current,
                                                collider_previous, cache_collision_meta);
            const auto &pairs =
                broadphase.build(bounds.minimum, bounds.maximum, bounds_filters, cache_collision_meta);
            const auto &geometry = narrowphase.build(collider_proxies, collider_geometry, collider_current,
                                                     pairs, cache_collision_meta);
            contact_cache.prepare(geometry, cache_owners, collider_current, cache_materials, cache_settings,
                                  cache_collision_meta, metadata);
            contacts_cache_source = &contact_cache.working();
            edges = &contact_cache.edges();
            graph_metadata = &contact_cache.graph_metadata();
        }
        const auto graph = constraint_schedule.build(schedule_vertices, *edges, *graph_metadata);
        rigid_contacts.begin(collider_current, *contacts_cache_source, contacts_settings, graph,
                             constraint_schedule.diagnostics(), *graph_metadata, metadata);
        rigid_integration.begin(collider_current, integration_velocity, primal_properties,
                                integration_settings, metadata);
        const auto probe = [&](unsigned color, unsigned mode) {
            sg_pass p{};
            p.compute = true;
            sg_begin_pass(&p);
            sg_apply_pipeline(joint_probe_pipeline);
            sg_bindings bindings{};
            bindings.views[0] = rigid_integration.working().view();
            bindings.views[1] = rigid_contacts.selected_properties().view();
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
        for (unsigned iteration = 0; iteration < f.iterations; ++iteration) {
            for (unsigned color = 0; color < cfg.max_colors; ++color) {
                if (iteration == 0)
                    probe(color, 0);
                rigid_contacts.assemble(color, rigid_integration.working(), primal_properties, metadata);
                rigid_primal.solve(rigid_integration.working(), rigid_integration.target(),
                                   rigid_contacts.selected_properties(), rigid_contacts.force_blocks(),
                                   primal_step, metadata);
                if (iteration == 0)
                    probe(color, 1);
            }
            rigid_contacts.dual(rigid_integration.working(), metadata);
        }
        rigid_integration.finish(collider_current, integration_velocity, primal_properties,
                                 integration_settings, metadata);
        rigid_contacts.finish(metadata);
        if (f.pipeline)
            contact_cache.commit(metadata);
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_contacts() {
    const auto &f = contacts_data;
    const auto &b = f.bodies;
    auto m = read(metadata)[0];
    if (m.z != f.error)
        std::fprintf(stderr, "contacts actual error=%u expected=%u\n", m.z, f.error);
    require(m.x == b.count && m.y == (f.error ? 0 : b.count) && m.z == f.error && m.w == 0x12345678,
            "contact physics metadata");
    auto pose = read(collider_current), velocity = read(integration_velocity),
         cache = read(*contacts_cache_source), probe = read(joint_probe_stats);
    for (unsigned i = 0; i < capacity; ++i) {
        require(probe[i].x == 0, "contact color property mask and unselected pose preservation");
        if (!f.error)
            require(probe[i].y == (i < b.count && b.properties[i].x != 0 ? f.steps : 0u),
                    "contact body selected once per color sweep");
    }
    if (f.error) {
        require(std::memcmp(pose.data(), b.pose.data(), pose.size() * sizeof(Record)) == 0,
                "contact failure preserves body pose");
        require(std::memcmp(velocity.data(), b.velocity.data(), velocity.size() * sizeof(Record)) == 0,
                "contact failure preserves velocity");
        if (!f.pipeline)
            require(std::memcmp(cache.data(), f.cache.data(), cache.size() * sizeof(Record)) == 0,
                    "contact failure preserves cache working history");
    } else {
        for (unsigned i = 0; i < capacity; ++i) {
            auto mode = b.velocity[i].w;
            if (i >= b.count || mode == 0) {
                for (unsigned j = 0; j < 2; ++j)
                    require(std::memcmp(&pose[j * capacity + i], &b.pose[j * capacity + i], sizeof(Record)) ==
                                0,
                            "fixed contact pose bits");
                for (unsigned j = 0; j < 3; ++j)
                    require(std::memcmp(&velocity[j * capacity + i], &b.velocity[j * capacity + i],
                                        sizeof(Record)) == 0,
                            "fixed contact velocity bits");
                continue;
            }
            auto p = fidgets::tests::unpack(pose[i]), ep = fidgets::tests::unpack(contacts_expected.pose[i]),
                 q = fidgets::tests::unpack(pose[capacity + i]),
                 eq = fidgets::tests::unpack(contacts_expected.pose[capacity + i]);
            require(pose[i].w == b.pose[i].w, "contact position reserved word");
            double norm = 0, dot = 0;
            for (unsigned k = 0; k < 4; ++k) {
                norm += double(q[k]) * q[k];
                dot += double(q[k]) * eq[k];
            }
            require(std::abs(norm - 1) < 2e-5, "contact quaternion norm");
            for (unsigned k = 0; k < 3; ++k)
                require(std::isfinite(p[k]) && std::abs(p[k] - ep[k]) < 3e-4f + 2e-6f * std::abs(ep[k]),
                        "contact CPU position");
            for (unsigned k = 0; k < 4; ++k)
                require(std::isfinite(q[k]) && std::abs(q[k] - (dot < 0 ? -eq[k] : eq[k])) < 5e-4f,
                        "contact CPU rotation");
            for (unsigned j = 0; j < 3; ++j) {
                auto v = fidgets::tests::unpack(velocity[j * capacity + i]),
                     ev = fidgets::tests::unpack(contacts_expected.velocity[j * capacity + i]);
                require(velocity[j * capacity + i].w == b.velocity[j * capacity + i].w,
                        "contact velocity reserved word");
                for (unsigned k = 0; k < 3; ++k) {
                    if (!(std::isfinite(v[k]) && std::abs(v[k] - ev[k]) < 2e-3f + 1e-3f * std::abs(ev[k])))
                        std::fprintf(stderr, "velocity body=%u field=%u/%u actual=%g expected=%g\n", i, j, k,
                                     v[k], ev[k]);
                    require(std::isfinite(v[k]) && std::abs(v[k] - ev[k]) < 2e-3f + 1e-3f * std::abs(ev[k]),
                            "contact CPU velocity");
                }
            }
        }
        for (unsigned i = 0; i < f.graph.edge_count; ++i) {
            unsigned base = 11 * i;
            require(cache[base + 7].w == contacts_expected.cache[base + 7].w, "contact stick/slip reference");
            for (unsigned field = 8; field <= 9; ++field) {
                auto a = fidgets::tests::unpack(cache[base + field]),
                     e = fidgets::tests::unpack(contacts_expected.cache[base + field]);
                for (unsigned k = 0; k < 3; ++k) {
                    float tolerance =
                        field == 8 ? .02f + .005f * std::abs(e[k]) : .05f + .02f * std::abs(e[k]);
                    if (!(std::isfinite(a[k]) && std::abs(a[k] - e[k]) < tolerance))
                        std::fprintf(stderr,
                                     "contact history i=%u field=%u/%u actual=%g expected=%g tolerance=%g\n",
                                     i, field, k, a[k], e[k], tolerance);
                    require(std::isfinite(a[k]) && std::abs(a[k] - e[k]) < tolerance,
                            "contact CPU multiplier/penalty");
                }
                require(cache[base + field].w == 0, "contact history padding");
            }
            auto lambda = fidgets::tests::unpack(cache[base + 8]),
                 penalty = fidgets::tests::unpack(cache[base + 9]);
            float mu = fidgets::tests::unpack(cache[base + 10])[0], bound = -lambda[0] * mu;
            require(lambda[0] <= 0 && std::hypot(lambda[1], lambda[2]) <= bound + 1e-4f * (1 + bound),
                    "contact unilateral force and Coulomb cone");
            for (unsigned k = 0; k < 3; ++k)
                require(penalty[k] >= 1 && penalty[k] <= 1e10, "contact penalty limits");
        }
    }
    if (f.pipeline) {
        auto committed = read(contact_cache.history());
        auto cm = read(contact_cache.history_metadata())[0];
        require(cm.x == (f.error ? 0 : f.graph.edge_count), "contact cache transactional count");
        if (f.error) {
            for (auto r : committed)
                require(r.x == 0 && r.y == 0 && r.z == 0 && r.w == 0,
                        "rejected contact solve preserves committed history");
        } else
            require(std::memcmp(committed.data(), cache.data(), cache.size() * sizeof(Record)) == 0,
                    "contact solve commits accepted cache history");
    }
    if (test_case == 1 || test_case == 7) {
        auto va = fidgets::tests::unpack(velocity[0]), vb = fidgets::tests::unpack(velocity[1]);
        for (unsigned k = 0; k < 3; ++k)
            require(std::abs(va[k] + vb[k]) < .002f, "contact pair linear momentum");
    }
    if (test_case == 1) {
        require(fidgets::tests::unpack(velocity[0])[2] < 0 && fidgets::tests::unpack(velocity[1])[2] > 0,
                "two-way contact separation");
    }
    if (test_case == 4)
        require(fidgets::tests::unpack(velocity[1])[0] < .3f, "friction slows sliding body");
    if (test_case == 6)
        require(fidgets::tests::unpack(velocity[capacity + 1])[1] < 0, "off-center contact torque");
    if (test_case == 8)
        for (unsigned k = 0; k < 3; ++k)
            require(fidgets::tests::unpack(cache[8])[k] == 0, "separated contact cannot attract");
    if (test_case == 25)
        require(cache[7].w == 0, "sliding clears stale stick flag");
    if (test_case == 34) {
        const auto linear = fidgets::tests::unpack(velocity[1]);
        const auto angular = fidgets::tests::unpack(velocity[capacity + 1]);
        require(linear[0] < .3f && angular[1] > 0, "floor friction converts sliding to spin");
        const float energy = .5f * linear[0] * linear[0] + .05f * angular[1] * angular[1];
        require(energy <= .046f, "floor friction tangential energy budget");
    }
    if (test_case == 22 || test_case == 27) {
        const auto state = read(rigid_contacts.working_state());
        require(fidgets::tests::unpack(state[16 + 8])[0] < 0 && fidgets::tests::unpack(state[16 + 9])[0] >= 1,
                "rejected interval had updated contact history");
    }
    std::printf("contacts case=%u operation=%u iterations=%u steps=%u bodies=%u errors=%u passed\n",
                test_case, operation, f.iterations, f.steps, m.y, m.z);
}
#endif
