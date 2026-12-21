MpmGrainStep combined_grain_step;
MpmGrainRetry mgs_retry;
StateCheckpoint mgs_root, mgs_partial, mgs_failure;
Storage mgs_late_velocity;
Storage mgs_points, mgs_geometry, mgs_settings, mgs_finish, mgs_material_meta,
    mgs_gate, mgs_spheres, mgs_motion, mgs_rotation, mgs_materials, mgs_ids,
    mgs_filters, mgs_grain_settings, mgs_grain_meta;
void run_mpm_grain_step() {
  mgs_retry.shutdown();
  mgs_root.shutdown();
  mgs_partial.shutdown();
  mgs_failure.shutdown();
  mpm_scene_world.shutdown();
  contact_solve.shutdown();
  grain_bridge.shutdown();
  combined_grain_step.shutdown();
  const bool pair = test_case == 121 || (test_case == 124 || test_case == 125);
  const unsigned n = (test_case == 128 || test_case == 129 || test_case == 136)
                         ? 3
                     : test_case == 133 ? 2
                     : pair             ? 2
                                        : 1;
  const float dt = .001f, damping = test_case == 123 ? 2.f : 0.f;
  const avbd::float3 gravity = (test_case == 118 || test_case == 123)
                                   ? avbd::float3{0, 0, -1}
                                   : avbd::float3{};
  MpmGridDescription grid;
  grid.size = {6, 6, 6};
  grid.spacing = .2f;
  MpmPoint point;
  point.position = test_case == 125 ? avbd::float3{.8f, .8f, .8f}
                                    : avbd::float3{.4f, .4f, .7f};
  point.velocity = (test_case == 118 || test_case == 123)
                       ? avbd::float3{}
                       : avbd::float3{.1f, 0, -.2f};
  if (test_case == 120)
    point.velocity.x = 100;
  if (test_case == 127)
    point.velocity = {.01f, 0, 0};
  if (test_case >= 130) {
    point.position = test_case == 136 ? avbd::float3{.4f, .4f, .7f}
                                      : avbd::float3{.8f, .8f, .8f};
    point.velocity = {60, 0, test_case == 136 ? -.2f : 0.f};

  }
  if(test_case==134)point.position.x=.6f;
  point.mass = 1;
  point.rest_volume = .001f;
  point.material = {0, 0, 0};
  auto packed = pack_mpm(grid, {point});
  if(test_case==132)packed.points[1].x=0x7fc00000u;
  const float inertia = .4f * 2 * .2f * .2f;
  std::vector<Record> spheres(n), motion(2 * n),
      rotation(n, exchange_pack({}, 1)), materials(2 * n),
      ids(n, Record{1, 1, 0, 0}), filters(n, Record{1, UINT32_MAX, 0, 0});
  for (unsigned i = 0; i < n; ++i) {
    spheres[i] = exchange_pack({.4f + i * (test_case == 121   ? .1f
                                           : test_case == 125 ? .401f
                                                              : .39f),
                                .4f, .4f},
                               .2f);
    motion[2 * i] = exchange_pack({}, 2);
    motion[2 * i + 1] = exchange_pack({}, inertia);
    materials[2 * i] = exchange_pack({100, 40, 2}, 1);
    materials[2 * i + 1] = exchange_pack({.6f, 0, 0});
  }
  if (test_case == 128 || test_case == 129 || test_case == 136) {
    spheres[2] = exchange_pack({1.191f, .4f, .4f}, .2f);
    motion[4] = exchange_pack({-2, 0, 0}, 2);
  }
  if (test_case == 125) {
    motion[0] = exchange_pack({15, 0, 0}, 2);
    motion[2] = exchange_pack({-15, 0, 0}, 2);
  }
  if (test_case == 127)
    motion[0] = exchange_pack({.01f, 0, 0}, 2);
  if (test_case >= 130) {
    for (unsigned i = 0; i < n; ++i)
      motion[2 * i] = exchange_pack(
          {60.f - (test_case == 136 && i == 2 ? 2.f : 0.f), 0, 0}, 2);
    if (test_case == 133)
      spheres[1] = exchange_pack({.5f, .4f, .4f}, .2f);
  }
  if(test_case==132||test_case==135) {
    for(unsigned i=0;i<n;++i)motion[2*i]=exchange_pack({},2);
    if(test_case==135)packed.points[1]=exchange_pack({},.001f);
  }
  if(test_case==136){
    point.velocity={.1f,0,-.2f}; packed.points[1]=exchange_pack(point.velocity,.001f);
    for(unsigned i=0;i<n;++i){motion[2*i]=exchange_pack({i==2?-2.f:0.f,0,0},2);materials[2*i]=exchange_pack({200000,40,2},1);}
  }
  const Record setting = exchange_pack({dt, gravity.x, gravity.y}, gravity.z),
               finish = exchange_pack({damping, 0, 0}),
               material_meta{1, 1, 0, 0}, grain_meta{n, n, 0, 123},
               gate{n, n, test_case == 122 ? 8u : 0u, 321};
  Record grain_settings[2]{
      setting,
      exchange_pack({damping, .2f, test_case == 125 ? .1f : .25f}, .125f)};
  if (test_case == 119)
    grain_settings[0].x = exchange_pack({.002f, 0, 0}).x;
  const unsigned error = test_case == 119                         ? 16777216u
                         : test_case == 120                       ? 33554432u
                         : (test_case == 121 || test_case == 125) ? 8388608u
                         : test_case == 122                       ? 8u
                         : test_case == 126                       ? 4194304u
                                                                  : 0u;
  auto expected_points = packed.points, expected_spheres = spheres,
       expected_motion = motion;
  if (!error && !pair && test_case < 127) {
    MpmDomain reference(grid, {point});
    reference.particle_to_grid(dt);
    reference.update_grid(gravity);
    avbd::float3 velocity = gravity * dt, omega{}, center{.4f, .4f, .4f};
    std::vector<unsigned> candidates;
    for (unsigned i = 0; i < 216; ++i)
      if (reference.grid()[i].mass > 0 &&
          avbd::length(reference.grid_position(i) - center) - .2f <= .1f)
        candidates.push_back(i);
    for (unsigned iteration = 0; iteration < 8; ++iteration) {
      avbd::float3 impulse{}, torque{};
      for (auto node : candidates) {
        MpmRigidContact c;
        c.grid_mass = reference.grid()[node].mass;
        c.grid_velocity = reference.grid()[node].velocity;
        c.body_mass = 2;
        c.body_velocity = velocity;
        c.body_angular_velocity = omega;
        c.body_center = center;
        c.point = reference.grid_position(node);
        const auto d = c.point - center;
        c.normal = avbd::length(d) > 1e-8f ? avbd::normalize(d)
                                           : avbd::float3{0, 0, 1};
        c.body_inertia = {inertia, inertia, inertia};
        c.friction = .6f;
        const auto e = exchange_mpm_rigid(c);
        const float weight = 1.f / candidates.size();
        reference.apply_grid_impulse(node, e.grid_impulse * weight);
        impulse += e.body_impulse * weight;
        torque += e.body_angular_impulse * weight;
      }
      velocity += impulse / 2;
      omega += torque / inertia;
    }
    reference.grid_to_particle(damping);
    reference.commit();
    expected_points = pack_mpm(grid, reference.points()).points;
    expected_spheres[0] = exchange_pack(center + velocity * dt, .2f);
    expected_motion[0] = exchange_pack(velocity * std::exp(-damping * dt), 2);
    expected_motion[1] =
        exchange_pack(omega * std::exp(-damping * dt), inertia);
  }
  if (test_case == 127) {
    expected_points[0] =
        exchange_pack(point.position + avbd::float3{.01f, 0, 0}, 1);
    expected_spheres[0] = exchange_pack({.41f, .4f, .4f}, .2f);
  }
  require(
      mgs_points.setup(9, "physics-state-mgs-source-points",
                       packed.points.data()) &&
          mgs_geometry.setup(2, "physics-state-mgs-source-grid",
                             packed.grid.data()) &&
          mgs_settings.setup(1, "physics-state-mgs-source-settings",
                             &setting) &&
          mgs_finish.setup(1, "physics-state-mgs-source-finish", &finish) &&
          mgs_material_meta.setup(1, "physics-state-mgs-source-material-meta",
                                  &material_meta) &&
          mgs_gate.setup(1, "physics-state-mgs-common", &gate) &&
          mgs_spheres.setup(n, "physics-state-mgs-source-spheres",
                            spheres.data()) &&
          mgs_motion.setup(2 * n, "physics-state-mgs-source-motion",
                           motion.data()) &&
          mgs_rotation.setup(n, "physics-state-mgs-source-rotation",
                             rotation.data()) &&
          mgs_materials.setup(2 * n, "physics-state-mgs-source-materials",
                              materials.data()) &&
          mgs_ids.setup(n, "physics-state-mgs-source-ids", ids.data()) &&
          mgs_filters.setup(n, "physics-state-mgs-source-filters",
                            filters.data()) &&
          mgs_grain_settings.setup(2, "physics-state-mgs-source-grain-settings",
                                   grain_settings) &&
          mgs_grain_meta.setup(1, "physics-state-mgs-source-grain-meta",
                               &grain_meta) &&
          combined_grain_step.setup({{1, 216}, {n, 16, 64}, 64, 8}, mgs_motion),
      "MPM grain interval setup");
  if (test_case == 126 || test_case >= 128) {
    std::vector<Record> bad(3 * n);
    bad[0] = {0x7fc00000u, 0, 0, 1};
    require(mgs_late_velocity.setup(3 * n, "physics-state-mgs-late-velocity",
                                    bad.data()) &&
                grain_bridge.setup(n),
            "late participant setup");
  }
  const MpmGrainInput input{mgs_points,
                            mgs_geometry,
                            mgs_settings,
                            mgs_finish,
                            mgs_material_meta,
                            mgs_gate,
                            {mgs_spheres, mgs_motion, mgs_rotation,
                             mgs_materials, mgs_ids, mgs_filters,
                             mgs_grain_settings, mgs_grain_meta}};
  if (test_case >= 130) {
    const unsigned levels = test_case == 136 ? 4 : test_case == 131 ? 1 : 2;
    require(mgs_retry.setup(combined_grain_step, input,
                            test_case == 135 ? .002f : dt, levels),
            "retry setup");
    if (test_case == 130) {
      const MpmGrainInput swapped{input.points, input.grid, input.settings,
                                  input.finish, input.gate, input.material_metadata,
                                  input.grains};
      bool rejected = false;
      try {
        mgs_retry.step(swapped);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "retry rejects swapped metadata and gate");
    }
#if defined(__EMSCRIPTEN__)
    EM_ASM({ window.__mpmAudit.begin(); });
#endif
    mgs_retry.step(input);
    if (test_case == 134)
      mgs_retry.step(input);
    sg_commit();
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
          window.__mpmAudit.end();
          window.mpmFixtureResult = ({testCase : $0});
        },
        test_case);
#else
    const auto clock = read(mgs_retry.clock())[0];
    const auto status = read(mgs_retry.schedule().state());
    const bool accepted =
        test_case == 130 || test_case == 134 || test_case == 136;
    const unsigned expected_error =
        test_case == 131 || test_case == 133   ? 8388608u
        : test_case == 132 || test_case == 135 ? 16777216u
                                               : 0u;
    std::printf(
        "MPM grain retry case=%u ticks=%u level=%u attempts=%u error=%u\n",
        test_case, clock.x, status[0].x, status[0].w, clock.z);
    require(clock.x == (accepted ? (test_case == 134 ? 2u : 1u) : 0u) &&
                clock.y == 0 && clock.z == expected_error &&
                clock.w == unsigned(accepted),
            "retry clock/error");
    require(status[0].z == (accepted ? 1u : 2u), "retry terminal status");
    require(status[0].x == (test_case==136?4u:accepted || test_case == 133 ? 2u
                            : test_case == 131           ? 1u
                                                         : 0u),
            "retry subdivision level");
    const auto actual_points = read(mgs_points),
               actual_spheres = read(mgs_spheres),
               actual_motion = read(mgs_motion);
    if (!accepted) {
      for (const auto &entry :
           std::vector<std::pair<std::vector<Record>, std::vector<Record>>>{
               {actual_points, packed.points},
               {actual_spheres, spheres},
               {actual_motion, motion},
               {read(mgs_rotation), rotation}})
        require(std::memcmp(entry.first.data(), entry.second.data(),
                            entry.first.size() * 16) == 0,
                "exhausted retry root preservation");
    } else {
      const float shift = test_case == 136 ? 0.f : test_case == 134 ? .12f : .06f;
      float p[4], g[4];
      std::memcpy(p, &actual_points[0], 16);
      std::memcpy(g, &actual_spheres[0], 16);
      require(std::isfinite(p[0]) &&
                  std::abs(p[0] - point.position.x - shift) < .002f &&
                  std::abs(g[0] - .4f - shift) < .002f,
              "whole interval displacement");
      if (test_case == 136) {
        const auto h = read(combined_grain_step.grains().history_metadata());
        require(h[0].x >= 2, "retry accepted new grain contact history");
      }
    }
    require(read(mgs_settings)[0].x == setting.x &&
                read(mgs_grain_settings)[0].x == grain_settings[0].x,
            "outer timestep restored");
    if (++test_case == 137)
      sapp_request_quit();
#endif
    return;
  }
  if (test_case >= 128) {
    const auto state = combined_grain_step.checkpoint_state(input);
    require(state.size() == 15 &&
                mgs_root.setup(state, "physics-state-mgs-root") &&
                mgs_partial.setup(state, "physics-state-mgs-partial") &&
                mgs_failure.setup({&mgs_gate}, "physics-state-mgs-failure"),
            "combined checkpoint setup");
#if defined(__EMSCRIPTEN__)
    EM_ASM({ window.__mpmAudit.begin(); });
#endif
    const auto step = [&] {
      combined_grain_step.prepare(input);
      combined_grain_step.merge_errors(input);
      combined_grain_step.commit(input);
    };
    step();
    mgs_root.save();
    step();
    mgs_partial.save();
    combined_grain_step.prepare(input);
    combined_grain_step.merge_errors(input);
    grain_bridge.pack(mgs_spheres, mgs_motion, mgs_rotation, mgs_materials,
                      mgs_ids, mgs_geometry, mgs_grain_meta);
    grain_bridge.prepare_scatter(mgs_late_velocity, mgs_motion, mgs_ids,
                                 mgs_gate);
    combined_grain_step.commit(input);
    mgs_failure.save();
    mgs_root.restore_if_failed(mgs_gate);
    if (test_case == 129)
      step();
    sg_commit();
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
          window.__mpmAudit.end();
          window.mpmFixtureResult = ({testCase : $0});
        },
        test_case);
#else
    require(read(mgs_failure.saved(mgs_gate))[0].z == 4194304u,
            "late failure captured before rollback");
    const auto &history = combined_grain_step.grains();
    const auto root_count =
        read(mgs_root.saved(history.history_metadata()))[0].x;
    const auto partial_count =
        read(mgs_partial.saved(history.history_metadata()))[0].x;
    require(root_count > 0 && partial_count > root_count,
            "checkpoint contact birth");
    const auto old_sort = read(mgs_root.saved(history.history_sorted()));
    const auto new_sort = read(mgs_partial.saved(history.history_sorted()));
    require(std::memcmp(old_sort.data(), new_sort.data(),
                        old_sort.size() * 16) != 0,
            "persistent history lookup changed");
    const auto nonzero = [&](const Storage &storage) {
      const auto records = read(storage);
      for (const auto &record : records) {
        float f[4];
        std::memcpy(f, &record, 16);
        for (unsigned k = 0; k < 3; ++k)
          if (std::isfinite(f[k]) && std::abs(f[k]) > 1e-9f)
            return true;
      }
      return false;
    };
    require(nonzero(mgs_root.saved(history.history())),
            "accepted friction history exists");
    require(nonzero(mgs_root.saved(
                combined_grain_step.contacts().boundary_reactions())),
            "accepted material reaction exists");
    const auto &expected = test_case == 128 ? mgs_root : mgs_partial;
    for (const auto *source : state) {
      const auto actual = read(*source), saved = read(expected.saved(*source));
      require(std::memcmp(actual.data(), saved.data(), actual.size() * 16) == 0,
              "combined rollback/replay bit exact");
    }
    std::printf("MPM grain checkpoint case=%u contacts=%u->%u passed\n",
                test_case, root_count, partial_count);
    if (++test_case == 137)
      sapp_request_quit();
#endif
    return;
  }
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          points : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + 36)),
          spheres : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + 4 * $3)),
          motion : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + 8 * $3)),
          n : $3,
          error : $4,
          pair : $5
        });
        window.__mpmAudit.begin();
      },
      expected_points.data(), expected_spheres.data(), expected_motion.data(),
      n, error, pair);
#endif
  for (unsigned interval = 0; interval < (test_case == 127 ? 1000u : 1u);
       ++interval) {
    combined_grain_step.prepare(input);
    combined_grain_step.merge_errors(input);
    if (test_case == 126) {
      grain_bridge.pack(mgs_spheres, mgs_motion, mgs_rotation, mgs_materials,
                        mgs_ids, mgs_geometry, mgs_grain_meta);
      grain_bridge.prepare_scatter(mgs_late_velocity, mgs_motion, mgs_ids,
                                   mgs_gate);
    }
    combined_grain_step.commit(input);
    sg_commit();
  }
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0});
      },
      test_case);
#else
  const auto actual_points = read(mgs_points),
             actual_spheres = read(mgs_spheres),
             actual_motion = read(mgs_motion),
             actual_rotation = read(mgs_rotation);
  const auto flags = read(mgs_gate)[0].z;
  std::printf("MPM grain interval case=%u error=%u expected=%u\n", test_case,
              flags, error);
  require(flags == error, "MPM grain interval common error");
  const auto compare = [&](const std::vector<Record> &a,
                           const std::vector<Record> &b) {
    if (error)
      require(std::memcmp(a.data(), b.data(), a.size() * 16) == 0,
              "Rejected combined state changed");
    else
      for (unsigned i = 0; i < a.size(); ++i) {
        float x[4], y[4];
        std::memcpy(x, &a[i], 16);
        std::memcpy(y, &b[i], 16);
        for (unsigned k = 0; k < 4; ++k)
          require(std::isfinite(x[k]) && std::abs(x[k] - y[k]) < 3e-5f,
                  "Combined CPU oracle");
      }
  };
  if (error || !pair) {
    compare(actual_points, expected_points);
    compare(actual_spheres, expected_spheres);
    compare(actual_motion, expected_motion);
  }
  if (error)
    compare(actual_rotation, rotation);
  if (!error) {
    float particle[4];
    std::memcpy(particle, &actual_points[1], 16);
    avbd::float3 momentum{particle[0], particle[1], particle[2]};
    for (unsigned i = 0; i < n; ++i) {
      float v[4];
      std::memcpy(v, &actual_motion[2 * i], 16);
      momentum += avbd::float3{v[0], v[1], v[2]} * v[3];
      require(actual_motion[2 * i].w == motion[2 * i].w &&
                  actual_motion[2 * i + 1].w == motion[2 * i + 1].w,
              "Grain mass/inertia bits");
    }
    const auto expected =
        ((test_case == 127 ? avbd::float3{.03f, 0, 0} : point.velocity) +
         gravity * (dt * (1 + 2 * n))) *
        std::exp(-damping * dt);
    require(avbd::length(momentum - expected) < 3e-5f,
            "Combined linear momentum/gravity/damping");
    require(actual_points[0].w == packed.points[0].w &&
                actual_points[1].w == packed.points[1].w,
            "Material mass/reference volume bits");
    if (pair) {
      const auto forces = read(combined_grain_step.grains().accumulated());
      float a[4], b[4];
      std::memcpy(a, &forces[0], 16);
      std::memcpy(b, &forces[3], 16);
      require(a[0] < 0 && b[0] > 0 && std::abs(a[0] + b[0]) < 1e-6f,
              "DEM pair contributes equal/opposite repulsion alongside "
              "material contact");
    }
  }
  if (++test_case == 137)
    sapp_request_quit();
#endif
}
