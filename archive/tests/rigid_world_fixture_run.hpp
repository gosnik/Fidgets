#pragma once
RetrySchedule world_retry;
Storage world_retry_mode,world_retry_meta,world_retry_metrics;
StateCheckpoint world_checkpoint;
std::vector<Storage> world_checkpoint_before, world_checkpoint_after;
Storage world_checkpoint_target, world_checkpoint_source, world_checkpoint_meta, world_checkpoint_command;
bool world_running = false;
bool world_submitting = false;
unsigned world_submitted = 0;
unsigned world_end_case = fidgets::tests::rigid_world_case_count;
void submit_rigid_world();
RigidWorld device_world;
fidgets::tests::RigidWorldCase world_data;
fidgets::tests::RigidWorldReference world_expected;
Storage world_tray_metrics, world_timestep_packet, world_sieve_metrics, world_pile_metrics, world_basket_metrics;
Storage world_elastic_sieve_metrics;
Storage world_elastic_frozen, world_elastic_history_frozen, world_surface_history_frozen,
    world_pointer_frozen;
std::array<Storage, 20> world_grain_frozen, world_grain_after;
std::array<std::array<float, 2>, 3> mixed_loaded_heights{};
sg_shader world_elastic_shaders[11]{};
sg_pipeline world_elastic_pipelines[11]{};
std::array<double,3> elastic_sieve_empty_cpu{},elastic_sieve_empty_gpu{};
std::array<bool,3> elastic_sieve_cpu_valid{},elastic_sieve_gpu_valid{};
std::array<std::array<double,3>,3> basket_loaded_cpu{},basket_loaded_gpu{};
std::array<bool,3> basket_cpu_valid{},basket_gpu_valid{};
void cleanup_world_elastic_fixture() {
    world_retry.shutdown();world_retry_mode.shutdown();world_retry_meta.shutdown();world_retry_metrics.shutdown();
    world_checkpoint.shutdown();
    world_checkpoint_before.clear();world_checkpoint_after.clear();
    world_checkpoint_target.shutdown();world_checkpoint_source.shutdown();
    world_checkpoint_meta.shutdown();world_checkpoint_command.shutdown();
    for (auto &s : world_grain_frozen)
        s.shutdown();
    for (auto &s : world_grain_after)
        s.shutdown();
    world_tray_metrics.shutdown();
    world_sieve_metrics.shutdown();world_pile_metrics.shutdown();world_basket_metrics.shutdown();
    world_elastic_sieve_metrics.shutdown();
    world_timestep_packet.shutdown();
    world_elastic_frozen.shutdown();
    world_elastic_history_frozen.shutdown();
    world_surface_history_frozen.shutdown();
    world_pointer_frozen.shutdown();
    for (auto &p : world_elastic_pipelines) {
        if (p.id)
            sg_destroy_pipeline(p);
        p = {};
    }
    for (auto &s : world_elastic_shaders) {
        if (s.id)
            sg_destroy_shader(s);
        s = {};
    }
}
void world_elastic_dispatch(unsigned kernel, std::initializer_list<sg_view> views, unsigned count) {
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(world_elastic_pipelines[kernel]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto view : views)
        b.views[i++] = view;
    sg_apply_bindings(&b);
    sg_dispatch((count + 127) / 128, 1, 1);
    sg_end_pass();
}
void world_checkpoint_capture(bool after) {
    const auto sources=device_world.checkpoint_state();
    auto &buffers=after?world_checkpoint_after:world_checkpoint_before;
    for(unsigned i=0;i<sources.size();++i)
        world_elastic_dispatch(3,{sources[i]->view(),buffers[i].view()},sources[i]->count());
}
void world_elastic_capture() {
    const auto n = device_world.body_capacity(), m = device_world.node_positions().count();
    if (!m)
        return;
    world_elastic_dispatch(0,
                           {device_world.poses().view(), device_world.previous_poses().view(),
                            device_world.velocities().view(), device_world.node_positions().view(),
                            device_world.previous_nodes().view(), device_world.node_velocities().view(),
                            device_world.clock().view(), world_elastic_frozen.view()},
                           std::max(3 * n, m));
    if (device_world.pointer_selection().count())
        world_elastic_dispatch(3, {device_world.pointer_selection().view(), world_pointer_frozen.view()},
                               device_world.pointer_selection().count());
    if (device_world.surface_history().count())
        world_elastic_dispatch(3,
                               {device_world.surface_history().view(), world_surface_history_frozen.view()},
                               device_world.surface_history().count());
    const auto &e = device_world.elastic_solver().history(), &a = device_world.attachment_history(),
               &j = device_world.joint_history(), &c = device_world.contact_history();
    world_elastic_dispatch(1,
                           {j.view(), c.view(), device_world.contact_metadata().view(), e.view(), a.view(),
                            world_elastic_history_frozen.view()},
                           std::max({j.count(), c.count(), e.count(), a.count()}));
}
unsigned world_grain_state_count() { return device_world.grain_surface_solver().ready() ? 20 : 17; }
std::array<const Storage *, 20> world_grain_states() {
    const auto &g = device_world.grain_solver();
    return {&device_world.poses(),
            &device_world.previous_poses(),
            &device_world.velocities(),
            &device_world.grain_spheres(),
            &device_world.previous_grain_spheres(),
            &device_world.grain_motion(),
            &device_world.grain_rotations(),
            &device_world.joint_history(),
            &device_world.contact_history(),
            &device_world.contact_metadata(),
            &g.grains().history(),
            &g.grains().history_keys(),
            &g.grains().history_metadata(),
            &g.boundary().history(),
            &g.boundary().history_keys(),
            &g.boundary().history_metadata(),
            &device_world.clock(),
            &device_world.grain_surface_solver().history().history(),
            &device_world.grain_surface_solver().history().history_keys(),
            &device_world.grain_surface_solver().history().history_metadata()};
}
void world_grain_capture(bool after = false) {
    if (device_world.grains().empty())
        return;
    if (!after && device_world.pointer_selection().count())
        world_elastic_dispatch(3, {device_world.pointer_selection().view(), world_pointer_frozen.view()},
                               device_world.pointer_selection().count());
    auto states = world_grain_states();
    for (unsigned i = 0; i < world_grain_state_count(); ++i)
        world_elastic_dispatch(
            3, {states[i]->view(), (after ? world_grain_after[i] : world_grain_frozen[i]).view()},
            states[i]->count());
}
void run_rigid_world() {
    static bool mpm_rejection_checked=false;
    if(!mpm_rejection_checked){
        fidgets::physics::SceneDescription unsupported;
        unsupported.mpm.push_back({"unsupported GPU material A",{}, {}});
        unsupported.mpm.push_back({"unsupported GPU material B",{}, {}});
        bool rejected=false;
        // The composed world owns many stage descriptors; keep this setup-only
        // rejection probe off the small WASM call stack.
        try { auto probe = std::make_unique<RigidWorld>(); probe->setup(unsupported); }
        catch(const std::invalid_argument &) { rejected=true; }
        require(rejected,"GPU world must reject unsupported MPM pairs instead of dropping material");
        std::printf("Unsupported GPU multi-MPM scene rejected\n");
        mpm_rejection_checked=true;
    }
    world_data = fidgets::tests::rigid_world_case(test_case, operation);
    world_expected = fidgets::tests::rigid_world_reference(world_data);
    if(world_data.elastic_sieve){
        if(test_case==127){elastic_sieve_empty_cpu[operation]=world_expected.sieve_mean;elastic_sieve_cpu_valid[operation]=true;}
        if(test_case==129&&operation>0){
            require(elastic_sieve_cpu_valid[operation],"Empty elastic sieve CPU control required");
            const double sag=elastic_sieve_empty_cpu[operation]-world_expected.sieve_mean;
            std::printf("CPU elastic sieve mean sag=%g\n",sag);
            require(sag>.002,"CPU retained grain deforms elastic sieve");}
    }
    if(world_data.basket){
        if(test_case==125){basket_loaded_cpu[operation]=world_expected.basket_mean;basket_cpu_valid[operation]=true;}
        else if(operation==2){require(basket_cpu_valid[operation],"Run loaded basket case 125 before empty control");
            for(unsigned i=0;i<3;++i){const double sag=world_expected.basket_mean[i]-basket_loaded_cpu[operation][i];
                std::printf("CPU basket mean load sag %u: %.9g\n",i,sag);
                require(sag>.005,"CPU grain weight reaches mesh and both supports");}}
    }

    const auto old_mesh = device_world.deformables().empty() ? fidgets::physics::DeformableId{}
                                                             : device_world.deformables()[0].id;
    const auto old = device_world.bodies().empty() ? fidgets::physics::BodyId{} : device_world.bodies()[0];
    const auto old_grain =
        device_world.grains().empty() ? fidgets::physics::GrainId{} : device_world.grains()[0];
    auto setup_scene = world_data.scene;
    if (test_case == 106) setup_scene.world.timestep *= 2;
#if defined(__EMSCRIPTEN__)
    world_data.capacity.iterations_per_dispatch = EM_ASM_INT({
        return Number(new URLSearchParams(location.search).get('iterations-per-dispatch') || $0);
    }, world_data.capacity.iterations_per_dispatch);
    const int optimized_policy=EM_ASM_INT({const p=new URLSearchParams(location.search).get('gpu-policy');
        return p==='resident'?1:p==='direct'?2:p==='derivatives'?3:p==='parallel'?4:p==='parallel-direct'?5:0;});
    if(optimized_policy && setup_scene.deformables.empty() && setup_scene.grains.empty() &&
       setup_scene.mpm.empty() && setup_scene.bodies.size()<=511) {
        world_data.capacity.refit_broadphase=true;
        world_data.capacity.compact_active=world_data.capacity.gpu_sleeping=true;
        world_data.capacity.indirect_dispatch=optimized_policy!=2&&optimized_policy!=5;
        world_data.capacity.parallel_islands=world_data.capacity.parallel_constraints=optimized_policy>=4;
        world_data.capacity.cache_step_derivatives=optimized_policy==3;
    }
#endif
    require(device_world.setup(setup_scene, world_data.capacity), "device world setup");
    if (test_case == 106 || test_case == 107) {
        Record packet{};
        packet.x = test_case == 106 ? fidgets::tests::pack({float(world_data.scene.world.timestep),0,0,0}).x
                                  : operation == 0 ? 0u : operation == 1 ? 0x7fc00000u : 0x7f800000u;
        require(world_timestep_packet.setup(1, "physics-state-world-timestep-fixture", &packet),
                "resident timestep fixture setup");
    }
    require(!device_world.contains(old_grain), "old grain handle rejected after reset");
    for (auto id : device_world.grains()) {
        require(device_world.contains(id), "device grain handle");
        ++id.generation;
        require(!device_world.contains(id), "stale grain generation");
    }
    require(!device_world.contains(old_mesh), "old device deformable handle rejected after reset");
    require(!device_world.contains(old), "old device world handle rejected after reset");
    for (auto id : device_world.bodies()) {
        require(device_world.contains(id), "device body handle");
        ++id.generation;
        require(!device_world.contains(id), "stale device generation");
    }
    if (test_case == 23) {
        device_world.enqueue({device_world.bodies()[0], {1000, 0, 0}});
        device_world.step(); // Rejected device-resident batch.
        sg_commit();         // Explicit fixture setup boundary, before the execution audit.
        device_world.enqueue({device_world.bodies()[0], {1000, 0, 0}}); // Pending host batch.
        require(device_world.setup(world_data.scene, world_data.capacity),
                "reset clears both command queues");
    }
    unsigned total_nodes = 0;
    for (const auto &range : device_world.deformables()) {
        require(device_world.contains(range.id) && range.first == total_nodes,
                "device deformable handle/range");
        total_nodes += range.count;
        auto stale = range.id;
        ++stale.generation;
        require(!device_world.contains(stale), "stale deformable generation");
    }
    if (total_nodes) {
        require(total_nodes == device_world.node_positions().count(), "complete device node ranges");
        require(world_elastic_frozen.setup(7 * device_world.body_capacity() + 3 * total_nodes + 1,
                                           "physics-state-world-elastic-frozen"),
                "world node snapshot");
        require(world_elastic_history_frozen.setup(device_world.joint_history().count() +
                                                       device_world.contact_history().count() + 1 +
                                                       device_world.elastic_solver().history().count() +
                                                       device_world.attachment_history().count(),
                                                   "physics-state-world-elastic-history-frozen"),
                "world history snapshot");
    }
    if (total_nodes || !device_world.grains().empty()) {
        if (!world_elastic_shaders[0].id) {
            const sg_shader_desc *descs[] = {world_elastic_capture_shader_desc(sg_query_backend()),
                                             world_elastic_history_shader_desc(sg_query_backend()),
                                             world_elastic_fault_shader_desc(sg_query_backend()),
                                             world_surface_history_shader_desc(sg_query_backend()),
                                             world_tray_stability_shader_desc(sg_query_backend()),
                                             world_timestep_fixture_shader_desc(sg_query_backend()),
                                             world_retry_fixture_shader_desc(sg_query_backend()),
                                             world_sieve_fixture_shader_desc(sg_query_backend()),
                                             world_pile_fixture_shader_desc(sg_query_backend()),
                                             world_basket_fixture_shader_desc(sg_query_backend()),
                                             world_elastic_sieve_fixture_shader_desc(sg_query_backend())};
            for (unsigned i = 0; i < 11; ++i) {
                world_elastic_shaders[i] = sg_make_shader(descs[i]);
                require(sg_query_shader_state(world_elastic_shaders[i]) == SG_RESOURCESTATE_VALID,
                        "world elastic fixture shader");
                sg_pipeline_desc p{};
                p.compute = true;
                p.shader = world_elastic_shaders[i];
                p.label = descs[i]->label;
                world_elastic_pipelines[i] = sg_make_pipeline(&p);
            }
        }
    }
    if (device_world.surface_history().count())
        require(world_surface_history_frozen.setup(device_world.surface_history().count(),
                                                   "physics-state-world-surface-history-frozen"),
                "world surface checkpoint");
    if (device_world.pointer_selection().count())
        require(world_pointer_frozen.setup(device_world.pointer_selection().count(),
                                           "physics-state-world-pointer-frozen"),
                "pointer selection checkpoint");
    if (!device_world.grains().empty()) {
        const auto states = world_grain_states();
        for (unsigned i = 0; i < world_grain_state_count(); ++i)
            for (auto pair : {std::make_pair(&world_grain_frozen[i], "before"),
                              std::make_pair(&world_grain_after[i], "after")}) {
                auto name = std::string("physics-state-world-grain-") + pair.second + "-" + std::to_string(i);
                require(pair.first->setup(states[i]->count(), name.c_str()), "world grain snapshots");
            }
    }
    if (world_data.stability) {
        const Record initial[2]{{},{unsigned(world_data.scene.grains.size()),0,0,0}};
        require(world_tray_metrics.setup(2, "physics-state-world-tray-stability", initial),
                "Tray stability metrics");
    }
    if(world_data.elastic_sieve){const Record initial[3]{{},{world_data.steps-std::min(world_data.steps,2000u),0,unsigned(world_data.scene.grains.size()),test_case==129?1u:0u},{}};
        require(world_elastic_sieve_metrics.setup(3,"physics-state-world-elastic-sieve-metrics",initial),"elastic sieve metrics");}
    if(world_data.basket){const Record initial[3]{{},{world_data.steps-world_data.basket_window,0,unsigned(world_data.scene.grains.size()),0},{}};
        require(world_basket_metrics.setup(3,"physics-state-world-basket-metrics",initial),"basket metrics");}
    if(world_data.pile){const Record initial[3]{{},{},{world_data.steps>=6000?world_data.steps-1000:~0u,0,0,0}};
        require(world_pile_metrics.setup(3,"physics-state-world-pile-metrics",initial),"pile metrics");}
    if(world_data.sieve){const Record initial{0x7f7fffffu,0x7f7fffffu,0,0};
        require(world_sieve_metrics.setup(1,"physics-state-world-sieve-metrics",&initial),"sieve metrics");}
    if(test_case==114 || test_case==115){
        const Record mode{test_case==115?3+operation:operation,0,0,0},zero{};
        require(world_retry.setup(.008f,2),"retry schedule setup");
        require(world_retry.max_attempts()==7 && world_retry.resident_bytes()==96,"retry schedule bounds/storage");
        require(world_retry_mode.setup(1,"physics-state-retry-test-mode",&mode) &&
                world_retry_meta.setup(1,"physics-state-retry-test-meta",&zero) &&
                world_retry_metrics.setup(1,"physics-state-retry-test-metrics",&zero),"retry fixture setup");
    }
    if ((test_case >=109 && test_case<=113) || test_case==145) {
        const Record command{0,0,8,0};
        require(world_checkpoint_command.setup(1,"physics-state-checkpoint-test-command",&command),"world rewind predicate");
        const auto sources=device_world.checkpoint_state();
        require(world_checkpoint.setup(sources),"complete world checkpoint setup");
        world_checkpoint_before.resize(sources.size());world_checkpoint_after.resize(sources.size());
        for(unsigned i=0;i<sources.size();++i){
            auto before=std::string("physics-state-world-checkpoint-before-")+std::to_string(i);
            auto after=std::string("physics-state-world-checkpoint-after-")+std::to_string(i);
            require(world_checkpoint_before[i].setup(sources[i]->count(),before.c_str()) &&
                    world_checkpoint_after[i].setup(sources[i]->count(),after.c_str()),"world checkpoint verification buffers");
        }
#if defined(__EMSCRIPTEN__)
        EM_ASM({window.computeCheckpointCount=$0;},sources.size());
#endif
    }
    if (test_case == 108) {
        const unsigned count=operation==0?1:operation==1?129:257;
        std::vector<Record> original(count),changed(count);
        for(unsigned i=0;i<count;++i){original[i]={i,~i,i*17u,0x7fc00000u+i};changed[i]={~i,i,~(i*17u),i};}
        const Record zero{},command{0,0,operation==1?0u:8u,0};
        require(world_checkpoint_target.setup(count,"physics-state-checkpoint-test-target",original.data()) &&
                world_checkpoint_source.setup(count,"physics-state-checkpoint-test-source",changed.data()) &&
                world_checkpoint_meta.setup(1,"physics-state-checkpoint-test-meta",&zero) &&
                world_checkpoint_command.setup(1,"physics-state-checkpoint-test-command",&command),"checkpoint fixture setup");
        require(world_checkpoint.setup({&world_checkpoint_meta,&world_checkpoint_target}),"checkpoint setup");
        require(world_checkpoint.resident_bytes()==(count+2)*sizeof(Record),"checkpoint storage accounting");
        bool rejected=false;
        try{world_checkpoint.restore_if_failed(world_checkpoint_meta);}catch(const std::logic_error &){rejected=true;}
        require(rejected,"checkpoint rejects restore before save");
    }
    capacity = device_world.body_capacity();
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            function copy(p, n) { return Array.from(HEAPU32.subarray(p >>> 2, (p >>> 2) + n)); }
            window.computeWorldGrainExpected =
                ([ copy($0, $4 * 4), copy($1, $4 * 8), copy($2, $4 * 4), copy($3, $4 * 4) ]);
        },
        world_expected.grain[0].data(), world_expected.grain[1].data(), world_expected.grain[2].data(),
        world_expected.grain[3].data(), world_data.scene.grains.size());
    EM_ASM({window.computeWorldMaterialExpected=Array.from(HEAPU32.subarray($0>>>2,($0>>>2)+$1*4));},world_expected.material.data(),world_expected.material.size());
    const auto retained = fidgets::tests::rigid_world_retained_commands(world_data, device_world.bodies());
    EM_ASM(
        {
            window.computeWorldExpected = ({
                pose : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $2 * 8)),
                velocity : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + $2 * 12)),
                retained : Array.from(HEAPU32.subarray($3 >>> 2, ($3 >>> 2) + $4 * 4)),
                nodes : Array.from(HEAPU32.subarray($5 >>> 2, ($5 >>> 2) + $8 * 4)),
                nodeVelocity : Array.from(HEAPU32.subarray($6 >>> 2, ($6 >>> 2) + $8 * 4)),
                previousNodes : Array.from(HEAPU32.subarray($7 >>> 2, ($7 >>> 2) + $8 * 4)),
                pointer : Array.from(HEAPU32.subarray($9 >>> 2, ($9 >>> 2) + 4))
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        world_expected.pose.data(), world_expected.velocity.data(), capacity, retained.data(),
        retained.size(), world_expected.nodes.data(), world_expected.node_velocity.data(),
        world_expected.previous_nodes.data(), total_nodes, &world_expected.pointer);
#endif
    world_elastic_capture();
    world_grain_capture();
    world_submitted = 0;
    world_submitting = true;
    submit_rigid_world();
}
void submit_rigid_world() {
    // Match a bounded application submission schedule for the long mixed scene.
    // One enormous WebGPU command buffer can exhaust browser/driver bookkeeping.
    // State and the execution audit persist across frames; no host state query.
    const unsigned end =
        std::min(world_data.steps,
                 world_submitted + ((test_case == 33 || test_case == 51 || test_case == 52 || test_case >= 70)
                                        ? 4u
                                        : world_data.steps));
    for (unsigned i = world_submitted; i < end; ++i) {
        if (world_data.error && i == world_data.accepted) {
            world_grain_capture();
            world_elastic_capture();
        }
        if ((test_case == 106 && i == 0) || (test_case == 107 && i == 1))
            world_elastic_dispatch(5, {world_timestep_packet.view(), device_world.integration_settings().view()}, 1);
        if (world_data.elastic_fault && i == 2) {
            world_elastic_dispatch(2, {device_world.elastic_metadata().view()}, 1);
        }
        for (const auto &c : world_data.live)
            if (c.step == i){
                if(c.angular)device_world.enqueue_angular(device_world.bodies()[c.body],c.impulse);
                else device_world.enqueue({device_world.bodies()[c.body], c.impulse, c.point, c.space});
            }
        if (i == 0 && (test_case == 18 || test_case == 22)) {
            const auto rejects = [&](const LiveRigidImpulse &c) {
                bool threw = false;
                try {
                    device_world.enqueue(c);
                } catch (const std::exception &) {
                    threw = true;
                }
                require(threw, "invalid/full live command leaves the valid batch intact");
            };
            auto id = device_world.bodies()[0];
            if (test_case == 18)
                rejects({id, {1, 0, 0}});
            else {
                auto stale = id;
                ++stale.generation;
                rejects({stale, {1, 0, 0}});
                auto foreign = id;
                ++foreign.world;
                rejects({foreign, {1, 0, 0}});
                rejects({id, {NAN, 0, 0}});
                rejects({id, {}, {INFINITY, 0, 0}});
                rejects({id, {}, {}, static_cast<LiveRigidImpulse::PointSpace>(99)});
                rejects({device_world.bodies()[1], {1, 0, 0}});
                rejects({device_world.bodies()[2], {1, 0, 0}});
            }
        }
        for(const auto &[step,index]:world_data.releases)if(step==i)device_world.release_constraint(index);
        for (const auto &c : world_data.pointer)
            if (c.step == i) {
                if (c.action == 1)
                    device_world.begin_pointer(c.ray);
                else if (c.action == 2)
                    device_world.move_pointer(c.ray);
                else
                    device_world.release_pointer();
            }
        if((test_case==114 || test_case==115) && i==0){
            world_retry.begin();
            for(unsigned j=0;j<world_retry.max_attempts();++j){
                world_retry.prepare();
                world_elastic_dispatch(6,{world_retry.attempt().view(),world_retry_mode.view(),world_retry_meta.view(),world_retry_metrics.view()},1);
                world_retry.finish(world_retry_meta);
            }
        }
        if(test_case==108 && i==0){
            world_checkpoint.save();
            world_elastic_dispatch(3,{world_checkpoint_source.view(),world_checkpoint_target.view()},world_checkpoint_target.count());
            world_elastic_dispatch(3,{world_checkpoint_command.view(),world_checkpoint_meta.view()},1);
            world_checkpoint.restore_if_failed(operation==0?world_checkpoint_command:world_checkpoint_meta);
        }
        if (((test_case==109 || test_case==112 || test_case==113 || test_case==145) && i==0) || ((test_case==110 || test_case==111) && i==1)) {
            device_world.flush_commands();
            device_world.flush_commands(); // Empty repeated flush must not duplicate input.
            world_checkpoint_capture(false);
            world_checkpoint.save();
        }
        if (test_case==111 && i==2)
            world_elastic_dispatch(2,{device_world.elastic_metadata().view()},1);
        device_world.step();
        if (((test_case==109 || test_case==112 || test_case==113 || test_case==145) && i==1) || ((test_case==110 || test_case==111) && i==2)) {
            world_checkpoint.restore_if_failed(test_case==111?device_world.metadata():world_checkpoint_command);
            world_checkpoint_capture(true);
        }
        if(world_data.pile)
            world_elastic_dispatch(8,{device_world.grain_spheres().view(),device_world.grain_motion().view(),world_pile_metrics.view()},1);
        if(world_data.sieve)
            world_elastic_dispatch(7,{device_world.grain_spheres().view(),device_world.grain_motion().view(),world_sieve_metrics.view()},1);
        if(world_data.elastic_sieve)
            world_elastic_dispatch(10,{device_world.node_positions().view(),device_world.node_velocities().view(),
                (device_world.grain_spheres().count()?device_world.grain_spheres():device_world.node_positions()).view(),
                (device_world.grain_motion().count()?device_world.grain_motion():device_world.node_velocities()).view(),world_elastic_sieve_metrics.view()},1);
        if(world_data.basket)
            world_elastic_dispatch(9,{device_world.poses().view(),device_world.node_positions().view(),
                (device_world.grain_spheres().count()?device_world.grain_spheres():device_world.node_positions()).view(),
                (device_world.grain_motion().count()?device_world.grain_motion():device_world.node_velocities()).view(),world_basket_metrics.view()},1);
        if (world_data.stability)
            world_elastic_dispatch(4,
                                   {device_world.poses().view(), device_world.velocities().view(),
                                    device_world.node_positions().view(),
                                    device_world.node_velocities().view(),
                                    (device_world.grain_spheres().count()?device_world.grain_spheres():device_world.node_positions()).view(),
                                    (device_world.grain_motion().count()?device_world.grain_motion():device_world.node_velocities()).view(),
                                    device_world.clock().view(), world_tray_metrics.view()},
                                   1);
    }
    world_submitted = end;
    world_submitting = world_submitted != world_data.steps;
    if (!world_submitting)
        world_grain_capture(true);
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
std::array<float, 3> tray_loaded_heights{};
bool tray_loaded_measured = false;
void check_rigid_world() {
    if(world_data.elastic_sieve){const auto m=read(world_elastic_sieve_metrics);const auto v=fidgets::tests::unpack(m[0]);
        const double mean=v[2]/m[1].y;
        std::printf("Elastic sieve case=%u samples=%u flags=%u rim=%.9g upward=%g max-edge=%g\n",test_case,m[0].x,m[0].y,mean,v[3],fidgets::tests::unpack(m[2])[0]);
        require(m[0].x==world_data.steps&&m[0].y==0&&m[1].y==std::min(world_data.steps,2000u),"GPU elastic sieve interval envelope");
        if(test_case==127){elastic_sieve_empty_gpu[operation]=mean;elastic_sieve_gpu_valid[operation]=true;}
        if(operation>0&&test_case==128)require(fidgets::tests::unpack(read(device_world.grain_spheres())[0])[2]<.2f,"GPU small grain passes elastic sieve");
        if(operation>0&&test_case==129){
            require(elastic_sieve_gpu_valid[operation],"Empty elastic sieve GPU control required");
            const double sag=elastic_sieve_empty_gpu[operation]-mean;
            std::printf("GPU elastic sieve mean sag=%g\n",sag);
            require(sag>.002&&v[3]>.01f,"GPU elastic sieve load and upward reaction");}
    }
    if(world_data.basket){const auto m=read(world_basket_metrics);const auto values=fidgets::tests::unpack(m[0]);
        std::array<double,3> mean{};for(unsigned i=0;i<3;++i)mean[i]=values[i+1]/m[0].x;
        const auto up=fidgets::tests::unpack(m[2])[0];
        std::printf("Basket case=%u window=%u samples=%u flags=%u means=%.9g,%.9g,%.9g upward=%g\n",test_case,m[0].x,m[1].y,m[1].w,mean[0],mean[1],mean[2],up);
        require(m[0].x==world_data.basket_window&&m[1].y==world_data.steps&&m[1].w==0,"GPU basket retention and window samples");
        if(test_case==125){basket_loaded_gpu[operation]=mean;basket_gpu_valid[operation]=true;
            if(operation==2)require(up>.01f,"GPU basket pushes grains upward");}
        else if(operation==2){require(basket_gpu_valid[operation],"Loaded basket GPU control is required");
            for(unsigned i=0;i<3;++i){const double sag=mean[i]-basket_loaded_gpu[operation][i];
                std::printf("GPU basket mean load sag %u: %.9g\n",i,sag);
                require(sag>.005,"GPU grain weight reaches mesh and both supports");}}
    }

    if(world_data.pile){const auto m=read(world_pile_metrics);const auto a=fidgets::tests::unpack(m[0]),b=fidgets::tests::unpack(m[1]);
        const auto c=read(device_world.clock())[0];
        std::printf("Pile samples=%u flags=%u peak_speed=%g overlap=%g settle_speed=%g contacts=%u top=%g clock=%u error=%u\n",m[0].x,m[0].y,a[2],a[3],b[0],m[1].y,b[2],c.x,c.z);
        require(m[0].x==world_data.steps&&m[0].y==0,"GPU pile interval envelope");
        if(world_data.steps>=6000)require(b[0]<.15f&&b[2]>.25f&&b[2]<.7f&&m[1].y>=13,"GPU pile settling window and stacked contacts");
    }

    if(world_data.moving_sieve){
        const auto poses=read(device_world.poses());const float travel=float(world_data.scene.world.timestep)*world_data.steps*.02f;
        for(unsigned i=0;i<18;++i){const auto p=fidgets::tests::unpack(poses[i]);
            const auto e=world_data.scene.bodies[i].description.position+fidgets::avbd::float3{travel,0,0};
            require(fidgets::avbd::length(fidgets::avbd::float3{p[0],p[1],p[2]}-e)<.0005f,"GPU sieve bars translate together");}
        const auto g=fidgets::tests::unpack(read(device_world.grain_spheres())[1]);
        std::printf("Moving sieve travel=%g retained_grain_x=%g\n",travel,g[0]);
        if(world_data.steps>=3000)require(g[0]>.5f+.25f*travel,"GPU moving sieve entrains retained grain");
    }
    if(world_data.sieve){
        const auto m=read(world_sieve_metrics)[0];const auto v=fidgets::tests::unpack(m);
        const auto clock=read(device_world.clock())[0];
        std::printf("Sieve diagnostics min=%.8g,%.8g flags=%u samples=%u clock=%u error=%u\n",v[0],v[1],m.z,m.w,clock.x,clock.z);
        require(m.z==0&&m.w==world_data.steps&&v[0]<.52f&&v[1]>.52f,"GPU sieve passage/retention throughout run");
        if(world_data.steps>=3000){const auto g=read(device_world.grain_spheres()),motion=read(device_world.grain_motion());
            require(fidgets::tests::unpack(g[0])[2]<.2f,"GPU sieve passed grain reached catch floor");
            for(unsigned i:{0u,2u}){const auto a=fidgets::tests::unpack(motion[i]);
                require(std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])<.15f,"GPU sieve grains settled");}}
        std::printf("GPU sieve min heights %.8g %.8g samples=%u\n",v[0],v[1],m.w);
    }
    if(test_case>=116 && test_case<=120){
        const auto s=read(device_world.retry_state());
        std::printf("World retry level=%u slot=%u status=%u attempts=%u restarts=%u observed=%u final=%u\n",s[0].x,s[0].y,s[0].z,s[0].w,s[1].x,s[1].y,s[1].z);
        require(s[0].z==(world_data.error?2u:1u),"world retry terminal status");
        if(test_case==116 || test_case>=119)require(s[0].x>0 && s[0].w>1,"world fixture exercised timestep recovery");
        if(test_case==118)require(s[0].w==1,"fatal capacity error did not retry");
    }
    if(test_case==114 || test_case==115){
        const auto s=read(world_retry.state()); const auto m=read(world_retry_metrics)[0];
        const unsigned error=operation==0?1u:operation==1?524288u:8388609u;
        const Record a=test_case==115?Record{0,0,2,1}:operation==0?Record{0,1,1,1}:operation==1?Record{2,4,1,7}:Record{2,0,2,3};
        const Record b=test_case==115?Record{0,error,error,0}:operation==0?Record{}:operation==1?Record{2,8388608,0,0}:Record{2,8388608,8388608,0};
        const Record metrics=test_case==115||operation==0?Record{1,1,1,0}:operation==1?Record{7,3,3,0}:Record{3,3,1,0};
        require(std::memcmp(&s[0],&a,sizeof(Record))==0 && std::memcmp(&s[1],&b,sizeof(Record))==0,"retry progress and terminal state");
        require(std::memcmp(&m,&metrics,sizeof(Record))==0,"retry timestep and command/publication flags");
    }
    if((test_case>=109 && test_case<=113)||test_case==145)
        for(unsigned i=0;i<world_checkpoint_before.size();++i){
            const auto a=read(world_checkpoint_before[i]),b=read(world_checkpoint_after[i]);
            require(a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(Record))==0,"world checkpoint bit-exact restoration");
        }
    if(test_case==108){
        const auto data=read(world_checkpoint_target);
        for(unsigned i=0;i<data.size();++i){const Record expected=operation==1?Record{~i,i,~(i*17u),i}:Record{i,~i,i*17u,0x7fc00000u+i};
            require(std::memcmp(&data[i],&expected,sizeof(Record))==0,"checkpoint restores every bit or leaves successful state");}
        require(read(world_checkpoint_meta)[0].z==0,"checkpoint predicate restored before later buffers");
    }
    if (test_case == 91 || test_case == 92) {
        const float body = fidgets::tests::unpack(read(device_world.poses())[0])[2];
        const float node = fidgets::tests::unpack(read(device_world.node_positions())[2])[2];
        if (test_case == 91) {
            mixed_loaded_heights[operation] = {body, node};
            require(fidgets::tests::unpack(read(device_world.grain_motion())[0])[2] > 0,
                    "Elastic surface pushes grain upward");
        } else {
            require(body > mixed_loaded_heights[operation][0] + 1e-7f &&
                        node > mixed_loaded_heights[operation][1] + 1e-7f,
                    "Grain load reaches elastic node and rigid support");
        }
    }
    if (test_case == 95 || test_case == 104) {
        require(read(world_grain_frozen[19])[0].x > 0, "Mixed rollback has accepted grain/surface contacts");
        const auto history = read(world_grain_frozen[17]);
        bool friction = false;
        for (unsigned i = 1; i < history.size(); i += 2)
            friction |= ((history[i].x | history[i].y | history[i].z) & 0x7fffffffu) != 0;
        require(friction, "Mixed rollback preserves nonzero grain/surface friction");
    }

    const auto &f = world_data;
    if (test_case == 5 || (test_case >= 98 && test_case <= 104)) {
        const auto fault = read(device_world.first_fault())[0];
        const unsigned stage = test_case == 5 ? 9u : f.error ? (test_case == 98 ? 1u : 8u) : 0u;
        require(fault.x == stage && fault.y == (f.error ? f.accepted : 0u) && fault.z == 0 && fault.w == f.error,
                "Resident first fault identifies stage and accepted clock");
    }
    if (f.stability) {
        const auto m = read(world_tray_metrics)[0], clock = read(device_world.clock())[0];
        std::printf("Tray stability samples=%u errors=%u accepted=%u world-error=%u max-speed=%g max-edge-ratio=%g\n", m.x, m.y, clock.x, clock.z,
                    fidgets::tests::unpack(m)[2], fidgets::tests::unpack(m)[3]);
        if (device_world.first_fault().count()) {
            const auto fault = read(device_world.first_fault())[0];
            std::printf("First GPU fault stage=%u accepted=%u high=%u error=%u\n",fault.x,fault.y,fault.z,fault.w);
        }
        require(m.x == f.steps && m.y == 0, "Every tray interval stays within stability envelope");
    }
    auto c = read(device_world.clock())[0], m = read(device_world.metadata())[0];
    if (c.z != f.error || c.x != f.accepted)
        std::fprintf(stderr, "world actual steps=%u error=%u expected steps=%u error=%u\n", c.x, c.z,
                     f.accepted, f.error);
    require(c.x == f.accepted && c.y == 0 && c.z == f.error && c.w == (f.error ? 0u : 1u),
            "device clock acceptance");
    require(m.x == capacity && m.y == (f.error ? 0u : capacity) && m.z == f.error,
            "device world acceptance gate");
    if (device_world.pointer_selection().count()) {
        const auto selection = read(device_world.pointer_selection())[0], expected = world_expected.pointer;
        if (selection.x != expected.x || selection.y != expected.y || selection.w != expected.w)
            std::fprintf(stderr, "pointer GPU %u/%u/%u CPU %u/%u/%u\n", selection.x, selection.y, selection.w,
                         expected.x, expected.y, expected.w);
        require(selection.x == expected.x && selection.y == expected.y && selection.w == expected.w,
                "resident pointer selection and command acceptance");
    }
    if(device_world.has_mpm()) {
        const auto material=read(device_world.mpm_particles());
        if(test_case==147){
            const auto position=fidgets::tests::unpack(material[0]);
            require(position[0]>f.scene.mpm[0].points[0].position.x,
                    "half-cell material follows pointer without zero-mass impulse");
        }
        require(material.size()==world_expected.material.size(),"material record count");
        for(unsigned i=0;i<material.size();++i){const auto a=fidgets::tests::unpack(material[i]),e=fidgets::tests::unpack(world_expected.material[i]);
            for(unsigned k=0;k<4;++k){if(f.reference && std::abs(a[k]-e[k])>=.003f+.002f*std::abs(e[k]))std::fprintf(stderr,"material %u/%u GPU=%g CPU=%g\n",i,k,a[k],e[k]);require(std::isfinite(a[k]) && (!f.reference || std::abs(a[k]-e[k])<.003f+.002f*std::abs(e[k])),"shared material CPU trajectory");}}
    }
    auto pose = read(device_world.poses()), velocity = read(device_world.velocities());
    if (test_case >= 43 && test_case <= 50 && operation == 0 && !f.error) {
        const auto reduction = read(device_world.surface_reduction_diagnostics())[0];
        require(reduction.z == 0 && reduction.x >= reduction.y && reduction.y > 0,
                "surface reduction generated valid contacts");
        if (test_case == 43 || test_case == 44 || test_case == 45 || test_case == 50)
            require(reduction.x >= 2 && reduction.y == 1, "shared feature receives exactly one contact");
        if (test_case == 46 || test_case == 48)
            require(reduction.x == 2 && reduction.y == 2, "distinct meshes/points retain both contacts");
        require(fidgets::tests::unpack(velocity[0])[2] > -.19f, "surface contact produces rigid reaction");
    }
    for (unsigned i = 0; i < capacity; ++i) {
        auto p = fidgets::tests::unpack(pose[i]), q = fidgets::tests::unpack(pose[capacity + i]);
        double norm = 0;
        for (unsigned k = 0; k < 4; ++k)
            norm += double(q[k]) * q[k];
        require(std::abs(norm - 1) < 2e-5, "device world unit quaternion");
        for (unsigned k = 0; k < 3; ++k)
            require(std::isfinite(p[k]), "device world finite position");
        if (!f.reference)
            continue;
        auto ep = fidgets::tests::unpack(world_expected.pose[i]),
             eq = fidgets::tests::unpack(world_expected.pose[capacity + i]);
        double dot = 0;
        for (unsigned k = 0; k < 4; ++k)
            dot += double(q[k]) * eq[k];
        for (unsigned k = 0; k < 3; ++k) {
            if (!(std::abs(p[k] - ep[k]) < 5e-4f + 2e-6f * std::abs(ep[k])))
                std::fprintf(stderr, "world position %u/%u actual=%g expected=%g\n", i, k, p[k], ep[k]);
            require(std::abs(p[k] - ep[k]) < 5e-4f + 2e-6f * std::abs(ep[k]), "device world CPU position");
        }
        for (unsigned k = 0; k < 4; ++k)
            require(std::abs(q[k] - (dot < 0 ? -eq[k] : eq[k])) < 5e-4f, "device world CPU orientation");
        for (unsigned field = 0; field < 3; ++field) {
            auto v = fidgets::tests::unpack(velocity[field * capacity + i]),
                 ev = fidgets::tests::unpack(world_expected.velocity[field * capacity + i]);
            for (unsigned k = 0; k < 3; ++k) {
                if (!(std::abs(v[k] - ev[k]) < .002f + .001f * std::abs(ev[k])))
                    std::fprintf(stderr, "world velocity %u/%u/%u actual=%g expected=%g\n", i, field, k, v[k],
                                 ev[k]);
                require(std::isfinite(v[k]) && std::abs(v[k] - ev[k]) < .002f + .001f * std::abs(ev[k]),
                        "device world CPU velocity");
            }
        }
    }
    if (!device_world.grains().empty()) {
        const auto gm = read(device_world.grain_metadata())[0];
        const unsigned count = f.scene.grains.size();
        require(gm.x == count && gm.y == (f.error ? 0 : count) && gm.z == f.error, "world grain shared gate");
        const unsigned indices[] = {3, 5, 6, 4};
        float pile_delta=0;
        for (unsigned k = 0; k < 4; ++k) {
            auto actual = read(world_grain_after[indices[k]]);
            const auto &expected = world_expected.grain[k];
            require(actual.size() == expected.size(), "world grain layout");
            for (unsigned i = 0; i < actual.size(); ++i) {
                auto a = fidgets::tests::unpack(actual[i]), e = fidgets::tests::unpack(expected[i]);
                if (k != 2)
                    require(actual[i].w == expected[i].w, "world grain radius/mass/inertia preserved");
                for (unsigned j = 0; j < (k == 2 ? 4u : 3u); ++j) {
                    if (!f.reference || f.stability) {
                        require(std::isfinite(a[j]), "Finite stable grain state");
                        if(f.pile)pile_delta=std::max(pile_delta,std::abs(a[j]-e[j]));
                        continue;
                    }
                    float tol = (k == 1 ? .002f : 3e-4f) + .001f * std::abs(e[j]);
                    if (!(std::isfinite(a[j]) && std::abs(a[j] - e[j]) <= tol))
                        std::fprintf(stderr, "world grain %u/%u/%u actual=%g expected=%g tol=%g\n", k, i, j,
                                     a[j], e[j], tol);
                    require(std::isfinite(a[j]) && std::abs(a[j] - e[j]) <= tol,
                            "world grain CPU trajectory");
                }
            }
        }
        if(f.pile&&!f.reference)std::printf("Pile CPU/GPU maximum state difference (diagnostic): %g\n",pile_delta);
        if (f.error) {
            for (unsigned i = 0; i < world_grain_state_count(); ++i) {
                if (i == 16)
                    continue;
                auto a = read(world_grain_after[i]), b = read(world_grain_frozen[i]);
                require(a.size() == b.size() &&
                            std::memcmp(a.data(), b.data(), a.size() * sizeof(Record)) == 0,
                        "world grain shared state/history rollback");
            }
            auto old = read(world_grain_frozen[16])[0];
            require(c.x == old.x && c.y == old.y, "world grain clock rollback");
            if (device_world.pointer_selection().count()) {
                const auto a = read(device_world.pointer_selection()), b = read(world_pointer_frozen);
                require(a.size() == b.size() &&
                            std::memcmp(a.data(), b.data(), a.size() * sizeof(Record)) == 0,
                        "Grain pointer selection and targets share world rollback");
            }
        }
        if (test_case == 75 || test_case == 76 || test_case == 81)
            require(read(device_world.contact_metadata())[0].x > 0, "grain-loaded rigid contact cache");
        if (test_case == 81)
            require(read(world_grain_frozen[12])[0].x > 0 && read(world_grain_frozen[15])[0].x > 0,
                    "both granular histories populated before world rejection");
    }
    if (device_world.node_positions().count()) {
        const unsigned nodes = device_world.node_positions().count();
        auto em = read(device_world.elastic_metadata())[0];
        require(em.x == nodes && em.y == (f.error ? 0u : nodes) && em.z == f.error,
                "common world elastic gate");
        auto p = read(device_world.node_positions()), v = read(device_world.node_velocities()),
             prev = read(device_world.previous_nodes());
        if (test_case == 51 || test_case == 52) {
            const auto centre = fidgets::tests::unpack(p[4]);
            require(centre[2] > .8f && centre[2] < 1.6f, "elastic tray remains suspended");
            for (unsigned i = 1; i <= (test_case == 51 ? 4u : 2u); ++i) {
                const auto body = fidgets::tests::unpack(pose[i]);
                const auto speed = fidgets::tests::unpack(velocity[i]);
                require(body[2] > 1 && body[2] < 3 && std::abs(body[0]) < 1.3f && std::abs(body[1]) < 1.1f,
                        "tray supports and loads remain above catch tray");
                require(std::abs(speed[0]) + std::abs(speed[1]) + std::abs(speed[2]) < 20,
                        "tray has bounded rigid velocities");
            }
            if (f.steps >= 120) {
                require(centre[2] < 1.49f, "weighted balls compress the elastic bowl");
                if (test_case == 51)
                    require(read(device_world.surface_metadata())[0].y > 0,
                            "tray generates live surface contacts");
            }
        }
        if (operation == 2 && (test_case == 51 || test_case == 52)) {
            const std::array<float, 3> heights{fidgets::tests::unpack(p[4])[2],
                                               fidgets::tests::unpack(pose[1])[2],
                                               fidgets::tests::unpack(pose[2])[2]};
            if (test_case == 51) {
                tray_loaded_heights = heights;
                tray_loaded_measured = true;
            } else if (tray_loaded_measured)
                for (unsigned i = 0; i < heights.size(); ++i)
                    require(tray_loaded_heights[i] < heights[i] - .005f,
                            "GPU ball load travels through elastic mesh to both rigid supports");
        }
        for (unsigned i = 0; i < nodes; ++i) {
            const auto compare = [&](const Record &actual, const Record &expected, bool velocity) {
                auto a = fidgets::tests::unpack(actual), b = fidgets::tests::unpack(expected);
                require(actual.w == expected.w, "node metadata retained");
                for (unsigned k = 0; k < 3; ++k) {
                    const float limit =
                        velocity ? .003f + .002f * std::abs(b[k]) : .0005f + 2e-6f * std::abs(b[k]);
                    if (!f.reference) {
                        require(std::isfinite(a[k]), "finite world node state");
                        if (!velocity && !p[i].w)
                            require(std::abs(a[k] - b[k]) < 1e-6f, "fixed world node remains anchored");
                        continue;
                    }
                    if (!(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < limit))
                        std::fprintf(stderr, "world node=%u axis=%u velocity=%u GPU=%g CPU=%g\n", i, k,
                                     velocity, a[k], b[k]);
                    require(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < limit,
                            "world elastic CPU trajectory");
                }
            };
            compare(p[i], world_expected.nodes[i], false);
            compare(v[i], world_expected.node_velocity[i], true);
            compare(prev[i], world_expected.previous_nodes[i], false);
        }
        if (f.error) {
            auto old_pose = read(device_world.previous_poses()), snapshot = read(world_elastic_frozen);
            const auto same = [](Record a, Record b) {
                return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
            };
            unsigned at = 0;
            for (const auto *array : {&pose, &old_pose, &velocity, &p, &prev, &v})
                for (auto record : *array)
                    require(same(record, snapshot[at++]),
                            "world rejection preserves all current/previous state bits");
            require(snapshot[at].x == c.x && snapshot[at].y == c.y,
                    "world rejection preserves accepted clock");
            if (device_world.pointer_selection().count()) {
                const auto pointer = read(device_world.pointer_selection()),
                           saved = read(world_pointer_frozen);
                for (unsigned i = 0; i < pointer.size(); ++i)
                    require(same(pointer[i], saved[i]), "pointer selection and target share rollback");
            }
            if (device_world.surface_history().count()) {
                const auto h = read(device_world.surface_history()),
                           saved = read(world_surface_history_frozen);
                for (unsigned i = 0; i < h.size(); ++i)
                    require(same(h[i], saved[i]), "world surface history shares rollback");
            }
            auto j = read(device_world.joint_history()), contacts = read(device_world.contact_history()),
                 cm = read(device_world.contact_metadata()),
                 e = read(device_world.elastic_solver().history()),
                 a = read(device_world.attachment_history()), h = read(world_elastic_history_frozen);
            at = 0;
            for (const auto *array : {&j, &contacts, &cm, &e, &a})
                for (auto record : *array)
                    require(same(record, h[at++]), "world rejection preserves all four history families");
        }
    }
    const auto queue = read(device_world.live_commands());
    const auto live = queue[0];
    require(live.x == f.queued && live.z == f.queue_error, "live commands commit or remain held with errors");
    const auto retained = fidgets::tests::rigid_world_retained_commands(f, device_world.bodies());
    require(retained.size() == 3 * live.x, "retained command oracle count");
    for (unsigned i = 0; i < retained.size(); ++i) {
        const auto a = queue[i + 1], b = retained[i];
        require(a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w,
                "rejected live command payload remains bit-exact and ordered");
    }
    auto history = read(device_world.contact_metadata())[0];
    if (test_case == 33) {
        const auto point = [&](int body, fidgets::avbd::float3 local) {
            if (body < 0)
                return local;
            auto p = fidgets::tests::unpack(pose[body]), q = fidgets::tests::unpack(pose[capacity + body]);
            return fidgets::avbd::transform({p[0], p[1], p[2]}, {q[0], q[1], q[2], q[3]}, local);
        };
        for (const auto &constraint : f.scene.constraints) {
            const auto &j = std::get<fidgets::physics::SceneJoint>(constraint);
            const float gap = fidgets::avbd::length(point(j.a, j.anchor_a) - point(j.b, j.anchor_b));
            if (gap >= .01f)
                std::fprintf(stderr, "mechanism joint gap=%g\n", gap);
            require(gap < .01f, "mechanism rigid joints remain connected");
        }
        const auto nodes = read(device_world.node_positions());
        for (const auto &a : f.scene.attachments) {
            const auto n =
                fidgets::tests::unpack(nodes[device_world.deformables()[a.deformable].first + a.node]);
            const float gap = fidgets::avbd::length(point(a.body, a.local_anchor) -
                                                    fidgets::avbd::float3{n[0], n[1], n[2]});
            require(gap < .01f, "mechanism attachments remain connected");
        }
        for (unsigned i = 0; i < capacity; ++i)
            for (unsigned field = 0; field < 2; ++field) {
                const auto v = fidgets::tests::unpack(velocity[field * capacity + i]);
                const float speed = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                require(std::isfinite(speed) && speed < 30, "mechanism avoids runaway velocity");
            }
        const auto plate = fidgets::tests::unpack(pose[1]);
        require(plate[2] > .6f && plate[2] < 2.8f, "mechanism platform remains in supporting frame");
        if (f.steps >= 120)
            require(plate[2] < 1.295f && history.x > 0, "rigid loads compress the shared elastic support");
        for (unsigned i : {2u, 3u, 4u})
            require(fidgets::tests::unpack(pose[i])[2] > .1f, "mechanism weights stay above the tray");
    }
    if (test_case == 4 || test_case == 5 || test_case == 6 || test_case == 7)
        require(history.x == 0, "rejected/excluded contact history stays empty");
    if (test_case >= 27 && test_case <= 32 && test_case != 31)
        require(history.x > 0, "coupled world generated and retained rigid contacts");
    if (test_case == 8) {
        require(history.x == 1, "sphere floor persistent contact");
        auto p = fidgets::tests::unpack(pose[1]);
        require(p[2] > .47f && p[2] < .52f, "sphere stays on floor");
    }
    if (test_case == 11 || test_case == 14 || test_case == 24) {
        require(history.x > 0, "collision board contacts generated");
        if (f.steps >= 120) {
            float displacement = 0;
            for (unsigned i = 4; i < 10; ++i)
                displacement = std::max(displacement, std::abs(fidgets::tests::unpack(pose[i])[0] -
                                                               f.scene.bodies[i].description.position.x));
            if (test_case != 14 && displacement <= .05f) {
                for (unsigned i = 2; i < 10; ++i) {
                    auto p = fidgets::tests::unpack(pose[i]);
                    auto v = fidgets::tests::unpack(velocity[i]);
                    std::fprintf(stderr, "board body=%u position=(%g,%g,%g) velocity=(%g,%g,%g)\n", i, p[0],
                                 p[1], p[2], v[0], v[1], v[2]);
                }
            }
            require(test_case != 14 ? displacement > .05f : displacement < .005f,
                    test_case != 14 ? "pendulum contact transfers motion to tower"
                                    : "unforced board has no horizontal tower motion");
        }
        for (unsigned i = 4; i < 10; ++i)
            require(fidgets::tests::unpack(pose[i])[2] > -.1f, "board blocks stay above tray");
    }
    std::printf("rigid_world case=%u operation=%u steps=%u accepted=%u bodies=%u "
                "errors=%u passed\n",
                test_case, operation, f.steps, c.x, capacity, c.z);
}
#endif
