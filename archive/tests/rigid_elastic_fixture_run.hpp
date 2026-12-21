#pragma once
bool coupled_running = false;
RigidElasticStep coupled_step;
AttachmentCoupling coupled_probe;
SurfaceContactSlots coupled_owner;
Storage coupled_owner_contacts, coupled_owner_samples, coupled_owner_materials, coupled_owner_metadata;
Storage coupled_pose, coupled_velocity, coupled_properties, coupled_rigid_settings, coupled_primal_settings,
    coupled_rigid_meta, coupled_nodes, coupled_node_velocity, coupled_elastic_settings, coupled_elastic_meta,
    coupled_interface_settings, coupled_frozen, coupled_command, coupled_joint_edges,
    coupled_joint_definitions, coupled_joint_meta, coupled_contact_cache, coupled_contact_meta,
    coupled_joint_settings, coupled_contact_settings, coupled_constraint_frozen, coupled_surface_patches,
    coupled_surface_frozen, coupled_surface_definitions, coupled_surface_metadata;
Storage coupled_node_forces, coupled_node_stability, coupled_prepared_frozen, coupled_prepared_constraints,
    coupled_prepared_surface;
sg_shader coupled_fixture_shaders[6]{};
sg_pipeline coupled_fixture_pipelines[6]{};
fidgets::tests::RigidElasticCase coupled_data;
fidgets::tests::RigidElasticReference coupled_expected;
void cleanup_coupled_fixture() {
    coupled_step.shutdown();
    for (auto *s : {&coupled_node_forces, &coupled_node_stability, &coupled_prepared_frozen,
                    &coupled_prepared_constraints, &coupled_prepared_surface})
        s->shutdown();
    coupled_probe.shutdown();
    coupled_owner.shutdown();
    for (auto *s :
         {&coupled_owner_contacts, &coupled_owner_samples, &coupled_owner_materials, &coupled_owner_metadata})
        s->shutdown();
    for (auto *s : {&coupled_pose,
                    &coupled_velocity,
                    &coupled_properties,
                    &coupled_rigid_settings,
                    &coupled_primal_settings,
                    &coupled_rigid_meta,
                    &coupled_nodes,
                    &coupled_node_velocity,
                    &coupled_elastic_settings,
                    &coupled_elastic_meta,
                    &coupled_interface_settings,
                    &coupled_frozen,
                    &coupled_command,
                    &coupled_joint_edges,
                    &coupled_joint_definitions,
                    &coupled_joint_meta,
                    &coupled_contact_cache,
                    &coupled_contact_meta,
                    &coupled_joint_settings,
                    &coupled_contact_settings,
                    &coupled_constraint_frozen,
                    &coupled_surface_patches,
                    &coupled_surface_frozen,
                    &coupled_surface_definitions,
                    &coupled_surface_metadata})
        s->shutdown();
    for (auto &p : coupled_fixture_pipelines) {
        if (p.id)
            sg_destroy_pipeline(p);
        p = {};
    }
    for (auto &s : coupled_fixture_shaders) {
        if (s.id)
            sg_destroy_shader(s);
        s = {};
    }
}
void coupled_fixture_dispatch(unsigned kernel, std::initializer_list<sg_view> views, unsigned count) {
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(coupled_fixture_pipelines[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_bindings(&b);
    sg_dispatch(count, 1, 1);
    sg_end_pass();
}
void run_coupled() {
    coupled_data = fidgets::tests::rigid_elastic_case(test_case, operation);
    const auto &f = coupled_data;
    const unsigned n = f.bodies.size(), m = f.nodes.size();
    capacity = n;
    require(coupled_step.setup({n, unsigned(f.joint_edges.size()), unsigned(f.contact_cache.size() / 11),
                                test_case >= 18 ? 4u : 1u, test_case >= 18 ? 4u : 1u,
                                unsigned(f.world.iterations)},
                               f.mesh, f.attachments, f.outer, nullptr,
                               f.dynamic_config.capacity ? std::vector<DeviceSurfaceContact>{} : f.surfaces,
                               f.dynamic_config),
            "coupled driver setup");
    coupled_expected = fidgets::tests::rigid_elastic_reference(f, coupled_step.elastic());
    if (f.dynamic_config.capacity) {
        require(coupled_surface_definitions.setup(f.surface_definitions.size(),
                                                  "physics-state-fixture-coupled-surface-definitions",
                                                  f.surface_definitions.data()),
                "dynamic definitions");
        require(coupled_surface_metadata.setup(1, "physics-state-fixture-coupled-surface-metadata",
                                               &f.surface_metadata),
                "dynamic metadata");
    }
    if (f.owner_adapter) {
        require(coupled_owner.setup({n, m, unsigned(f.owner_materials.size()),
                                     unsigned(f.owner_samples.size()), f.dynamic_config.capacity}),
                "surface owner setup");
        require(coupled_owner_contacts.setup(f.owner_contacts.size(), "physics-state-fixture-owner-contacts",
                                             f.owner_contacts.data()),
                "raw owner contacts");
        require(coupled_owner_samples.setup(f.owner_samples.size(), "physics-state-fixture-owner-samples",
                                            f.owner_samples.data()),
                "sample owners");
        require(coupled_owner_materials.setup(f.owner_materials.size(),
                                              "physics-state-fixture-owner-materials",
                                              f.owner_materials.data()),
                "owner materials");
        require(coupled_owner_metadata.setup(1, "physics-state-fixture-owner-metadata", &f.owner_metadata),
                "owner metadata");
    }
    const DynamicSurfaceSlots slots =
        f.owner_adapter ? coupled_owner.slots()
                        : DynamicSurfaceSlots{coupled_surface_definitions, coupled_surface_metadata};
    const Storage &surface_patches = f.owner_adapter ? coupled_owner.patches() : coupled_surface_patches;
    if (!f.surfaces.empty()) {
        require(coupled_surface_patches.setup(f.surface_patches.size(),
                                              "physics-state-fixture-coupled-surface-patches",
                                              f.surface_patches.data()),
                "surface patches");
        require(coupled_surface_frozen.setup(coupled_step.surfaces().history().count(),
                                             "physics-state-fixture-coupled-surface-frozen"),
                "surface snapshot");
    }
    require(coupled_pose.setup(2 * n, "physics-state-fixture-coupled-poses", f.pose.data()), "coupled poses");
    require(coupled_velocity.setup(3 * n, "physics-state-fixture-coupled-velocities", f.velocity.data()),
            "coupled velocities");
    require(coupled_properties.setup(n, "physics-state-fixture-coupled-properties", f.properties.data()),
            "coupled properties");
    require(coupled_nodes.setup(m, "physics-state-fixture-coupled-nodes", f.nodes.data()), "coupled nodes");
    require(coupled_node_velocity.setup(m, "physics-state-fixture-coupled-node-velocities",
                                        f.node_velocity.data()),
            "coupled node velocities");
    require(coupled_rigid_settings.setup(2, "physics-state-fixture-coupled-rigid-settings", f.rigid_settings),
            "coupled rigid settings");
    require(
        coupled_primal_settings.setup(1, "physics-state-fixture-coupled-primal-settings", &f.primal_settings),
        "coupled primal settings");
    require(coupled_elastic_settings.setup(2, "physics-state-fixture-coupled-elastic-settings",
                                           f.elastic_settings),
            "coupled elastic settings");
    require(coupled_interface_settings.setup(1, "physics-state-fixture-coupled-interface-settings",
                                             &f.interface_settings),
            "coupled interface settings");
    require(coupled_rigid_meta.setup(1, "physics-state-fixture-coupled-rigid-meta", &f.rigid_meta),
            "coupled rigid meta");
    require(coupled_elastic_meta.setup(1, "physics-state-fixture-coupled-elastic-meta", &f.elastic_meta),
            "coupled elastic meta");
    const Record jm{n, f.joint_count, 0, 0}, cm{n, f.contact_count, 0, 0};
    require(coupled_joint_edges.setup(f.joint_edges.size(), "physics-state-fixture-coupled-joint-edges",
                                      f.joint_edges.data()),
            "joint edges");
    require(coupled_joint_definitions.setup(f.joint_definitions.size(),
                                            "physics-state-fixture-coupled-joint-definitions",
                                            f.joint_definitions.data()),
            "joint definitions");
    require(coupled_joint_meta.setup(1, "physics-state-fixture-coupled-joint-meta", &jm), "joint metadata");
    require(coupled_contact_cache.setup(f.contact_cache.size(), "physics-state-fixture-coupled-cache",
                                        f.contact_cache.data()),
            "contact cache");
    require(coupled_contact_meta.setup(1, "physics-state-fixture-coupled-contact-meta", &cm),
            "contact metadata");
    require(
        coupled_joint_settings.setup(1, "physics-state-fixture-coupled-joint-settings", &f.joint_settings),
        "joint settings");
    require(coupled_contact_settings.setup(1, "physics-state-fixture-coupled-contact-settings",
                                           &f.contact_settings),
            "contact settings");
    require(coupled_constraint_frozen.setup(coupled_step.rigid().joint_history().count() +
                                                coupled_contact_cache.count(),
                                            "physics-state-fixture-coupled-constraint-frozen"),
            "constraint snapshot");
    const RigidElasticConstraints constraints{
        coupled_joint_edges,  coupled_joint_definitions, coupled_joint_meta,      coupled_contact_cache,
        coupled_contact_meta, coupled_joint_settings,    coupled_contact_settings};
    const unsigned history_count = coupled_step.elastic().history().count(),
                   attachment_count = coupled_step.attachments().history().count();
    require(coupled_frozen.setup(5 * n + 2 * m + history_count + attachment_count,
                                 "physics-state-fixture-coupled-frozen"),
            "coupled checkpoint");
    if (f.deferred) {
        require(
            coupled_node_forces.setup(m, "physics-state-fixture-coupled-node-forces", f.node_forces.data()),
            "Coupled node forces");
        if (!f.node_stability.empty())
            require(coupled_node_stability.setup(m, "physics-state-fixture-coupled-node-stability",
                                                 f.node_stability.data()),
                    "Coupled node stability");
        require(
            coupled_prepared_frozen.setup(coupled_frozen.count(),
                                          "physics-state-fixture-coupled-prepared-frozen") &&
                coupled_prepared_constraints.setup(coupled_constraint_frozen.count(),
                                                   "physics-state-fixture-coupled-prepared-constraints") &&
                coupled_prepared_surface.setup(coupled_surface_frozen.count(),
                                               "physics-state-fixture-coupled-prepared-surface"),
            "Coupled prepared snapshots");
    }
    const Record command{f.inject, f.surface_change, 0, 0};
    require(coupled_command.setup(1, "physics-state-fixture-coupled-command", &command),
            "coupled fault command");
    if (!coupled_fixture_shaders[0].id) {
        const sg_shader_desc *descs[] = {coupled_capture_shader_desc(sg_query_backend()),
                                         coupled_fault_shader_desc(sg_query_backend()),
                                         coupled_constraints_capture_shader_desc(sg_query_backend()),
                                         coupled_surface_capture_shader_desc(sg_query_backend()),
                                         coupled_surface_edit_shader_desc(sg_query_backend()),
                                         coupled_late_fault_shader_desc(sg_query_backend())};
        for (unsigned i = 0; i < 6; ++i) {
            coupled_fixture_shaders[i] = sg_make_shader(descs[i]);
            require(sg_query_shader_state(coupled_fixture_shaders[i]) == SG_RESOURCESTATE_VALID,
                    "coupled fixture shader");
            sg_pipeline_desc p{};
            p.compute = true;
            p.shader = coupled_fixture_shaders[i];
            p.label = descs[i]->label;
            coupled_fixture_pipelines[i] = sg_make_pipeline(&p);
        }
    }
    if (f.assembly_only) {
#if defined(__EMSCRIPTEN__)
        EM_ASM({
            window.computeCoupledDriverBuffers = new Map([... window.__computeAudit.buffers].filter(
                function(pair) { return pair[0].startsWith('physics-state-attachment-'); }));
        });
#endif
        require(coupled_probe.setup(n, m, f.attachments), "attachment force probe");
#if defined(__EMSCRIPTEN__)
        EM_ASM({
            const buffers = window.__computeAudit.buffers;
            buffers.set('physics-state-fixture-coupled-probe-forces',
                        buffers.get('physics-state-attachment-forces'));
            for (const[label, buffer] of window.computeCoupledDriverBuffers)
                buffers.set(label, buffer);
        });
#endif
    }
#if defined(__EMSCRIPTEN__)
    if (f.owner_adapter)
        EM_ASM({
            const buffers = window.__computeAudit.buffers;
            buffers.set('physics-state-fixture-coupled-surface-definitions',
                        buffers.get('physics-state-surface-owner-definitions'));
            buffers.set('physics-state-fixture-coupled-surface-metadata',
                        buffers.get('physics-state-surface-owner-metadata'));
            buffers.set('physics-state-fixture-coupled-surface-patches',
                        buffers.get('physics-state-surface-owner-patches'));
        });
#endif
    const RigidElasticInput in{
        coupled_pose,
        coupled_velocity,
        coupled_properties,
        coupled_rigid_settings,
        coupled_primal_settings,
        coupled_rigid_meta,
        {coupled_nodes, coupled_node_velocity, coupled_elastic_settings, coupled_elastic_meta},
        coupled_interface_settings};
    if (test_case == 25 && operation == 0) {
        const auto rejects = [&](auto call) {
            bool threw = false;
            try {
                call();
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "invalid surface setup/input rejected before dispatch");
        };
        SurfaceCoupling invalid;
        rejects([&] { invalid.setup(n, m, {{n, {0, 1, 2}}}); });
        rejects([&] { invalid.setup(n, m, {{0, {0, 1, m}}}); });
        rejects([&] { invalid.setup(n, m, {{0, {0, 0, 2}}}); });
        rejects([&] { coupled_step.step(in, &constraints); });
        rejects([&] { coupled_step.step(in, &constraints, &coupled_velocity); });
        rejects([&] { coupled_step.step(in, &constraints, &coupled_nodes); });
    }
    if (test_case == 76 && operation == 0) {
        const auto rejects = [&](auto call) {
            bool threw = false;
            try {
                call();
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "invalid owner mapping input rejected before dispatch");
        };
        rejects([&] {
            coupled_owner.build(coupled_pose, coupled_owner_metadata, coupled_owner_samples,
                                coupled_owner_materials);
        });
        rejects([&] {
            coupled_owner.build(coupled_owner_contacts, coupled_owner.slots().metadata, coupled_owner_samples,
                                coupled_owner_materials);
        });
    }
    if (test_case == 40 && operation == 0) {
        const auto rejects = [&](auto call) {
            bool threw = false;
            try {
                call();
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "invalid dynamic surface input rejected before dispatch");
        };
        rejects([&] { coupled_step.step(in, &constraints, &coupled_surface_patches); });
        for (const Storage *metadata : std::initializer_list<const Storage *>{
                 &coupled_rigid_meta, &coupled_surface_definitions,
                 &coupled_step.surfaces().slot_diagnostics(),
                 &coupled_step.elastic().dynamic_surface_schedule().diagnostics()}) {
            const DynamicSurfaceSlots aliased{coupled_surface_definitions, *metadata};
            rejects([&] { coupled_step.step(in, &constraints, &coupled_surface_patches, &aliased); });
        }
        const DynamicSurfaceSlots aliased{coupled_step.surfaces().dynamic_topology(),
                                          coupled_surface_metadata};
        rejects([&] { coupled_step.step(in, &constraints, &coupled_surface_patches, &aliased); });
    }
    if (test_case == 0 && operation == 0) {
        auto rejects = [&](auto call) {
            bool threw = false;
            try {
                call();
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "invalid coupled setup/input rejected");
        };
        RigidElasticStep bad;
        AttachmentCoupling bad_interface;
        rejects([&] { bad.setup(n, f.mesh, {}, 0, 32); });
        rejects([&] { bad.setup(n, f.mesh, {}, 8, 257); });
        rejects([&] { bad_interface.setup(n, m, {{n, 0, {}}}); });
        rejects([&] { bad_interface.setup(n, m, {{0, m, {}}}); });
        rejects([&] { bad_interface.setup(n, m, {{0, 0, {NAN, 0, 0}}}); });
        const RigidElasticInput aliased{
            coupled_pose,
            coupled_velocity,
            coupled_properties,
            coupled_rigid_settings,
            coupled_primal_settings,
            coupled_rigid_meta,
            {coupled_nodes, coupled_nodes, coupled_elastic_settings, coupled_elastic_meta},
            coupled_interface_settings};
        rejects([&] { coupled_step.step(aliased); });
    }
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeSurfaceHistoryExpected =
                Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4));
        },
        coupled_expected.surface_history.data(), coupled_expected.surface_history.size());
    EM_ASM(
        {
            window.computeCoupledExpected = ({
                pose : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $4 * 8)),
                velocity : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + $4 * 12)),
                nodes : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $5 * 4)),
                nodeVelocity : Array.from(HEAPU32.subarray($3 >>> 2, ($3 >>> 2) + $5 * 4)),
                forces : Array.from(HEAPU32.subarray($6 >>> 2, ($6 >>> 2) + $7 * 4)),
                jointHistory : Array.from(HEAPU32.subarray($8 >>> 2, ($8 >>> 2) + $9 * 4)),
                contactCache : Array.from(HEAPU32.subarray($10 >>> 2, ($10 >>> 2) + $11 * 4))
            });
            window.__computeAudit.begin();
        },
        coupled_expected.pose.data(), coupled_expected.velocity.data(), coupled_expected.nodes.data(),
        coupled_expected.node_velocity.data(), n, m, coupled_expected.forces.data(),
        coupled_expected.forces.size(), coupled_expected.joint_history.data(),
        coupled_expected.joint_history.size(), coupled_expected.contact_cache.data(),
        coupled_expected.contact_cache.size());
#endif
    auto capture = [&](bool prepared = false) {
        auto &state = prepared ? coupled_prepared_frozen : coupled_frozen;
        auto &constraints_saved = prepared ? coupled_prepared_constraints : coupled_constraint_frozen;
        auto &surface_saved = prepared ? coupled_prepared_surface : coupled_surface_frozen;
        if (!f.surfaces.empty())
            coupled_fixture_dispatch(3, {coupled_step.surfaces().history().view(), surface_saved.view()},
                                     (coupled_surface_frozen.count() + 127) / 128);
        coupled_fixture_dispatch(
            2,
            {coupled_step.rigid().joint_history().view(), coupled_contact_cache.view(),
             constraints_saved.view()},
            (std::max(coupled_step.rigid().joint_history().count(), coupled_contact_cache.count()) + 127) /
                128);
        coupled_fixture_dispatch(0,
                                 {coupled_pose.view(), coupled_velocity.view(), coupled_nodes.view(),
                                  coupled_node_velocity.view(), coupled_step.elastic().history().view(),
                                  coupled_step.attachments().history().view(), state.view()},
                                 (std::max({3 * n, m, history_count, attachment_count}) + 127) / 128);
    };
    capture();
    if (f.assembly_only) {
        const AttachmentInput a{coupled_pose,       coupled_properties,
                                coupled_nodes,      coupled_interface_settings,
                                coupled_rigid_meta, coupled_elastic_meta};
        coupled_probe.begin(a);
        coupled_probe.assemble(a);
        return;
    }
    for (unsigned step = 0; step < f.steps; ++step) {
        if (f.surface_change) {
            if (f.error && step == f.accepted)
                capture();
            coupled_fixture_dispatch(
                4,
                {f.owner_adapter ? coupled_owner_contacts.view() : coupled_surface_definitions.view(),
                 f.owner_adapter ? coupled_owner_metadata.view() : coupled_surface_metadata.view(),
                 coupled_command.view()},
                1);
        }
        if (f.inject && step == 2) {
            capture();
            coupled_fixture_dispatch(1,
                                     {coupled_elastic_settings.view(), coupled_rigid_meta.view(),
                                      coupled_elastic_meta.view(), coupled_command.view()},
                                     1);
        }
        if (f.owner_adapter)
            coupled_owner.build(coupled_owner_contacts, coupled_owner_metadata, coupled_owner_samples,
                                coupled_owner_materials);
        if (f.deferred) {
            auto rejects = [&](auto call) {
                bool threw = false;
                try {
                    call();
                } catch (const std::exception &) {
                    threw = true;
                }
                require(threw, "Deferred coupled lifecycle rejected");
            };
            capture();
            rejects([&] { coupled_step.commit(in); });
            rejects([&] {
                coupled_step.prepare(in, &constraints, &surface_patches, &slots, nullptr, &coupled_nodes);
            });
            rejects([&] {
                coupled_step.prepare(in, &constraints, &surface_patches, &slots, nullptr, nullptr,
                                     &coupled_node_forces);
            });
            coupled_step.prepare(in, &constraints, &surface_patches, &slots, nullptr, &coupled_node_forces,
                                 f.node_stability.empty() ? nullptr : &coupled_node_stability);
            capture(true);
            rejects([&] { coupled_step.prepare(in, &constraints, &surface_patches, &slots); });
            const RigidElasticInput wrong{
                in.poses,
                in.velocities,
                in.properties,
                in.integration_settings,
                in.primal_settings,
                in.rigid_metadata,
                {coupled_nodes, coupled_node_forces, coupled_elastic_settings, coupled_elastic_meta},
                in.interface_settings};
            rejects([&] { coupled_step.commit(wrong); });
            if (f.late_gate && step == 2) {
                const Storage *gates[] = {&coupled_elastic_meta, &coupled_rigid_meta, &coupled_joint_meta,
                                          &coupled_contact_meta, &coupled_surface_metadata};
                coupled_fixture_dispatch(5, {gates[f.late_gate - 1]->view()}, 1);
            }
            coupled_step.commit(in);
            rejects([&] { coupled_step.commit(in); });
        } else
            coupled_step.step(in, &constraints, f.surfaces.empty() ? nullptr : &surface_patches,
                              f.dynamic_config.capacity ? &slots : nullptr);
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_coupled() {
    const auto &f = coupled_data;
    const unsigned n = f.bodies.size(), m = f.nodes.size();
    const auto r = read(coupled_rigid_meta)[0], e = read(coupled_elastic_meta)[0];
    if (r.z != f.error || e.z != f.error)
        std::fprintf(stderr, "coupled errors rigid=%u elastic=%u expected=%u\n", r.z, e.z, f.error);
    require(r.x == n && e.x == m && r.y == (f.error ? 0u : n) && e.y == (f.error ? 0u : m) &&
                r.z == f.error && e.z == f.error && r.w == f.rigid_meta.w && e.w == f.elastic_meta.w,
            "common coupled acceptance gate");
    const auto p = read(coupled_pose), v = read(coupled_velocity), ep = read(coupled_nodes),
               ev = read(coupled_node_velocity), eh = read(coupled_step.elastic().history()),
               ah = read(coupled_step.attachments().history()), frozen = read(coupled_frozen);
    const auto same = [](Record a, Record b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; };
    if (f.late_gate) {
        const auto history = read(test_case == 94   ? coupled_step.rigid().joint_history()
                                  : test_case == 95 ? coupled_contact_cache
                                                    : coupled_step.surfaces().history());
        bool loaded = false;
        for (unsigned i = 0; i < history.size(); ++i) {
            if (test_case == 94 ? i % 5 == 0 : test_case == 95 ? i % 11 < 8 || i % 11 > 9 : i % 2 != 0)
                continue;
            const auto value = fidgets::tests::unpack(history[i]);
            for (unsigned k = 0; k < (test_case == 94 || test_case == 95 ? 3u : 1u); ++k)
                loaded |= value[k] != 0;
        }
        require(loaded, "Late failure retains nonzero accepted history");
    }
    if (f.deferred) {
        const Storage *before[] = {&coupled_frozen, &coupled_constraint_frozen, &coupled_surface_frozen};
        const Storage *after[] = {&coupled_prepared_frozen, &coupled_prepared_constraints,
                                  &coupled_prepared_surface};
        for (unsigned j = 0; j < 3; ++j) {
            const auto a = read(*before[j]), b = read(*after[j]);
            require(a.size() == b.size(), "Prepared snapshot size");
            for (unsigned i = 0; i < a.size(); ++i)
                require(same(a[i], b[i]), "Prepare leaves state and every history untouched");
        }
    }
    if (f.dynamic_config.capacity) {
        const auto meta =
                       read(f.owner_adapter ? coupled_owner.slots().metadata : coupled_surface_metadata)[0],
                   diag = read(coupled_step.surfaces().slot_diagnostics())[0];
        require(diag.x == meta.y && diag.w == f.dynamic_config.capacity && (diag.z & ~f.error) == 0,
                "dynamic slot diagnostics");
        if (!diag.z) {
            const auto definitions = read(f.owner_adapter ? coupled_owner.slots().definitions
                                                          : coupled_surface_definitions),
                       values = read(f.owner_adapter ? coupled_owner.patches() : coupled_surface_patches),
                       graph = read(coupled_step.surfaces().body_adjacency()),
                       topology = read(coupled_step.surfaces().dynamic_topology());
            std::vector<std::vector<unsigned>> lists(n);
            for (unsigned i = 0; i < definitions.size(); ++i) {
                bool active = i < meta.y && values[3 * i + 2].w == 1;
                const auto d = definitions[i];
                if (active)
                    lists[d.x].push_back(i);
                require(same(topology[i], active ? Record{d.y, d.z, d.w, ~0u} : Record{~0u, ~0u, ~0u, ~0u}),
                        "frozen elastic topology");
            }
            unsigned maximum = 0, offset = n;
            for (unsigned body = 0; body < n; ++body) {
                const auto &slots = lists[body];
                maximum = std::max(maximum, unsigned(slots.size()));
                require(same(graph[body], {offset, offset + unsigned(slots.size()), 0, 0}),
                        "complete body adjacency range");
                for (auto slot : slots)
                    require(same(graph[offset++], {slot, 0, 0, 0}), "stable contact slot ownership");
            }
            require(diag.y == maximum, "maximum body valence");
        }
    }
    if (!f.surfaces.empty()) {
        const auto history = read(coupled_step.surfaces().history()), saved = read(coupled_surface_frozen);
        if ((test_case == 74 || test_case == 75) && operation == 0 && f.accepted)
            require(fidgets::tests::unpack(history[0])[0] < -1e-7f,
                    "mixed assembly transfers a nonzero surface reaction");
        for (unsigned i = 0; i < history.size(); ++i) {
            if (f.error)
                require(same(history[i], saved[i]), "surface history shares exact common rollback");
            const auto actual = fidgets::tests::unpack(history[i]),
                       expected = fidgets::tests::unpack(coupled_expected.surface_history[i]);
            for (unsigned k = 0; k < (i % 2 ? 2u : 4u); ++k)
                require(std::isfinite(actual[k]) &&
                            std::abs(actual[k] - expected[k]) < 2e-5f + 2e-5f * std::abs(expected[k]),
                        "surface dual/penalty matches CPU force reference");
            if (i % 2)
                require(history[i].z == coupled_expected.surface_history[i].z && history[i].w == 0,
                        "surface history activation metadata");
            else
                require(actual[0] <= 0, "unilateral surface interface dual");
        }
        if (test_case == 37) {
            const auto residual = read(coupled_step.surfaces().diagnostics())[0];
            const auto values = fidgets::tests::unpack(residual);
            const float maximum = std::max(values[0], values[1]),
                        limit = fidgets::tests::unpack(f.interface_settings)[1];
            require(residual.z == f.outer && (f.error ? maximum > limit : maximum <= limit),
                    "surface residual rejection retains its diagnostic while held");
        }
        for (unsigned i = 0; i < f.surfaces.size(); ++i) {
            auto dual = fidgets::tests::unpack(history[2 * i]);
            auto material = fidgets::tests::unpack(f.surface_patches[3 * i]);
            if (f.surface_patches[3 * i + 2].w == 1 && f.accepted)
                require(std::hypot(dual[1], dual[2], dual[3]) <= material[3] * -dual[0] + 1e-6f,
                        "surface tangential reaction obeys Coulomb bound");
        }
    }
    if (f.error || f.assembly_only) {
        unsigned at = 0;
        for (const auto *array : {&p, &v, &ep, &ev, &eh, &ah})
            for (auto value : *array)
                require(same(value, frozen[at++]),
                        "coupled rejection preserves both domains and both histories bit-exactly");
    }
    if (test_case == 25 || test_case == 38 || test_case == 39 || test_case == 40 || test_case == 53 ||
        test_case == 54) {
        for (unsigned k = 0; k < 3; ++k) {
            float momentum = 0, initial = 0;
            for (unsigned i = 0; i < n; ++i) {
                float mass = fidgets::tests::unpack(f.properties[i])[0];
                momentum += mass * fidgets::tests::unpack(v[i])[k];
                if (k == 2)
                    initial -= .2f * mass;
            }
            for (unsigned i = 0; i < m; ++i) {
                float inverse_mass = fidgets::tests::unpack(ep[i])[3];
                if (inverse_mass > 0)
                    momentum += fidgets::tests::unpack(ev[i])[k] / inverse_mass;
            }
            require(std::abs(momentum - initial) < .002f, "two-way surface conserves linear momentum");
        }
    }
    if (test_case == 28 || test_case == 43)
        require(std::abs(fidgets::tests::unpack(v[n])[1]) > .001f,
                "off-centre surface contact produces torque");
    const auto jh = read(coupled_step.rigid().joint_history()), cc = read(coupled_contact_cache),
               cf = read(coupled_constraint_frozen);
    if (f.error || f.assembly_only) {
        unsigned at = 0;
        for (const auto *array : {&jh, &cc})
            for (auto value : *array)
                require(same(value, cf[at++]), "joint/contact history shares the rejection gate");
    }
    if (f.accepted) {
        for (unsigned i = 0; i < jh.size(); ++i) {
            if (i % 5 == 0) {
                require(same(jh[i], coupled_expected.joint_history[i]), "joint history identity");
                continue;
            }
            auto a = fidgets::tests::unpack(jh[i]),
                 b = fidgets::tests::unpack(coupled_expected.joint_history[i]);
            for (unsigned k = 0; k < 3; ++k) {
                if (!(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < .02f + .02f * std::abs(b[k])))
                    std::fprintf(stderr, "joint history record=%u axis=%u GPU=%g CPU=%g\n", i, k, a[k], b[k]);
                require(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < .02f + .02f * std::abs(b[k]),
                        "joint multiplier/penalty CPU reference");
            }
        }
        for (unsigned i = 0; i < f.contact_count; ++i)
            for (unsigned record = 8; record <= 9; ++record) {
                auto a = fidgets::tests::unpack(cc[11 * i + record]),
                     b = fidgets::tests::unpack(coupled_expected.contact_cache[11 * i + record]);
                for (unsigned k = 0; k < 3; ++k)
                    require(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < .02f + .02f * std::abs(b[k]),
                            "contact multiplier/penalty CPU reference");
            }
    }
    float position_error = 0, velocity_error = 0;
    auto compare = [&](const auto &actual, const auto &expected, bool velocity) {
        for (unsigned i = 0; i < actual.size(); ++i) {
            const auto a = fidgets::tests::unpack(actual[i]), b = fidgets::tests::unpack(expected[i]);
            require(actual[i].w == expected[i].w, "coupled state record metadata");
            for (unsigned k = 0; k < 3; ++k) {
                float error = std::abs(a[k] - b[k]);
                (velocity ? velocity_error : position_error) =
                    std::max(velocity ? velocity_error : position_error, error);
                const float tolerance =
                    velocity ? .004f + .01f * std::abs(b[k]) : .0005f + 5e-6f * std::abs(b[k]);
                if (!(std::isfinite(a[k]) && error < tolerance))
                    std::fprintf(stderr, "coupled %s index=%u axis=%u actual=%g expected=%g\n",
                                 velocity ? "velocity" : "position", i, k, a[k], b[k]);
                require(std::isfinite(a[k]) && error < tolerance, "coupled CPU trajectory");
            }
        }
    };
    if (f.accepted) {
        std::vector<Record> positions(p.begin(), p.begin() + n),
            expected_positions(coupled_expected.pose.begin(), coupled_expected.pose.begin() + n);
        compare(positions, expected_positions, false);
        compare(v, coupled_expected.velocity, true);
        compare(ep, coupled_expected.nodes, false);
        compare(ev, coupled_expected.node_velocity, true);
        for (unsigned i = 0; i < n; ++i) {
            auto q = fidgets::tests::unpack(p[n + i]),
                 expected = fidgets::tests::unpack(coupled_expected.pose[n + i]);
            float dot = 0;
            for (unsigned k = 0; k < 4; ++k)
                dot += q[k] * expected[k];
            for (unsigned k = 0; k < 4; ++k)
                require(std::abs(q[k] - (dot < 0 ? -expected[k] : expected[k])) < .0005f,
                        "coupled CPU orientation");
        }
    }
    if (test_case == 1 || test_case == 2) {
        float mass = fidgets::tests::unpack(f.properties[0])[0], a = fidgets::tests::unpack(v[0])[0],
              b = fidgets::tests::unpack(ev[0])[0];
        require(std::abs(mass * a + b - 1) < .002f, "two-way attachment conserves linear momentum");
        require(std::abs(a - 1 / (mass + 1)) < .002f && std::abs(b - 1 / (mass + 1)) < .002f,
                "both participants share the impulse");
    }
    if (test_case == 6)
        require(fidgets::tests::unpack(p[0])[2] > 1.8f, "elastic support retains the rigid load");
    if (f.assembly_only) {
        auto force = read(coupled_probe.force_blocks());
        for (unsigned i = 0; i < force.size(); ++i) {
            auto a = fidgets::tests::unpack(force[i]), b = fidgets::tests::unpack(coupled_expected.forces[i]);
            for (unsigned k = 0; k < 4; ++k)
                require(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < .003f + .00003f * std::abs(b[k]),
                        "attachment force/Hessian matches CPU penalty");
        }
    }
    const auto residual = read(coupled_step.attachments().diagnostics())[0];
    const auto residual_values = fidgets::tests::unpack(residual);
    require(std::isfinite(residual_values[0]) && std::isfinite(residual_values[1]) &&
                residual_values[0] >= 0 && residual_values[1] >= 0 && residual.z <= f.outer,
            "finite bounded interface diagnostics");
    if (test_case == 15) {
        const auto settings = fidgets::tests::unpack(f.interface_settings);
        const float maximum = std::max(residual_values[0], residual_values[1]);
        require(residual.z == f.outer && (f.error ? maximum > settings[1] : maximum <= settings[1]),
                "residual rejection retains the failing interval diagnostics");
    }
    if (test_case == 11 && f.error) {
        require(std::any_of(eh.begin(), eh.end(), [](Record x) { return x.x || x.y || x.z; }) &&
                    std::any_of(ah.begin(), ah.end(), [](Record x) { return x.x || x.y || x.z; }),
                "late rejection retains nonzero elastic and interface multiplier histories");
    }
    if (test_case == 0 && operation == 0) {
        AttachmentCoupling phase;
        require(phase.setup(n, m, {{0, 0, {}}}), "attachment phase fixture");
        const AttachmentInput in{coupled_pose,       coupled_properties,
                                 coupled_nodes,      coupled_interface_settings,
                                 coupled_rigid_meta, coupled_elastic_meta};
        const auto rejects = [&](auto call) {
            bool threw = false;
            try {
                call();
            } catch (const std::logic_error &) {
                threw = true;
            }
            require(threw, "unfinished attachment phase rejected");
        };
        rejects([&] { phase.commit(in); });
        phase.begin(in);
        rejects([&] { phase.begin(in); });
        rejects([&] { phase.finish(in); });
        rejects([&] { phase.commit(in); });
        rejects([&] { phase.dual(in); });
        phase.targets(in);
        rejects([&] { phase.targets(in); });
        rejects([&] { phase.assemble(in); });
        rejects([&] { phase.finish(in); });
        phase.dual(in);
        rejects([&] { phase.commit(in); });
        phase.finish(in);
        phase.finish(in); // Re-merge a late domain failure before the shared commit.
        rejects([&] { phase.assemble(in); });
        rejects([&] { phase.targets(in); });
        phase.commit(in);
        rejects([&] { phase.commit(in); });
    }
    std::printf("coupled case=%u operation=%u bodies=%u nodes=%u steps=%u accepted=%u error=%u "
                "max-position=%g max-velocity=%g passed\n",
                test_case, operation, n, m, f.steps, f.accepted, f.error, position_error, velocity_error);
}
#endif
