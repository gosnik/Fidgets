float free_material_body_z = 0;
void run_mpm_mechanism() {
  material_step.shutdown();
  material_rigid.shutdown();
  contact_solve.shutdown();
  transfer.shutdown();
  MpmGridDescription desc;
  desc.size = {5, 5, 5};
  desc.spacing = .25f;
  MpmPoint particle;
  particle.position = {.5f, .5f, .5f};
  particle.velocity = {0, 0, -1};
  particle.mass = 1;
  particle.rest_volume = .01f;
  particle.material = {0, 0, 0};
  const auto packed = pack_mpm(desc, {particle});
  Record poses[4]{exchange_pack({.5f, .5f, 0}), exchange_pack({.5f, .5f, 0}),
                  exchange_pack({}, 1), exchange_pack({}, 1)},
      velocities[6]{}, properties[2]{exchange_pack({2, 3, 4}, 5), Record{}},
      shapes[2]{exchange_pack({4, 4, .5f}), Record{}},
      filters[2]{{1, UINT32_MAX, 0, 0}, {1, UINT32_MAX, 0, 0}}, materials[2]{};
  velocities[0].w = 1;
  shapes[0].w = 1;
  shapes[1].w = 2;
  Record edge{0, 1, 1, 0},
      definitions[3]{exchange_pack({}, 1e8f), Record{},
                     exchange_pack({1, 1e8f, 0})},
      history[5]{{1, 0, 1, 0},
                 Record{},
                 Record{},
                 exchange_pack({1e8f, 1e8f, 1e8f}),
                 Record{}},
      cache[11]{};
  Record mm{1, 0, 0, 4321}, gate{2, 0, 0, 1234},
      jm{2, test_case == 74 ? 0u : 1u, 0, 4321}, cm{2, 0, 0, 4321},
      step = exchange_pack({.001f, 0, 0}),
      finish = exchange_pack({test_case == 76 ? -1.0f : 0.0f, 0, 0}),
      integration[2]{step, exchange_pack({.5f, 1e-7f, 100}, 100)},
      primal = exchange_pack({.001f, 2, .5f}, 1e-5f),
      joint = exchange_pack({.95f, 1e10f, 1e6f}, .99f),
      contact = exchange_pack({.95f, 1e6f, .99f}, 1e-5f);
  const unsigned error = test_case == 76 ? invalid_mpm_state : 0;
  require(
      points.setup(9, "physics-state-mpm-mechanism-points",
                   packed.points.data()) &&
          geometry.setup(2, "physics-state-mpm-mechanism-grid",
                         packed.grid.data()) &&
          settings.setup(1, "physics-state-mpm-mechanism-settings", &step) &&
          finish_settings.setup(1, "physics-state-mpm-mechanism-finish",
                                &finish) &&
          metadata.setup(1, "physics-state-mpm-mechanism-material-meta", &mm) &&
          boundary_poses.setup(4, "physics-state-mpm-mechanism-poses", poses) &&
          boundary_velocities.setup(6, "physics-state-mpm-mechanism-velocity",
                                    velocities) &&
          boundary_properties.setup(2, "physics-state-mpm-mechanism-properties",
                                    properties) &&
          boundary_shapes.setup(2, "physics-state-mpm-mechanism-shapes",
                                shapes) &&
          boundary_filters.setup(2, "physics-state-mpm-mechanism-filters",
                                 filters) &&
          boundary_materials.setup(2, "physics-state-mpm-mechanism-materials",
                                   materials) &&
          boundary_commit_gate.setup(1, "physics-state-mpm-mechanism-common",
                                     &gate) &&
          material_edges.setup(1, "physics-state-mpm-mechanism-edges", &edge) &&
          material_definitions.setup(
              3, "physics-state-mpm-mechanism-definitions", definitions) &&
          material_joint_meta.setup(1, "physics-state-mpm-mechanism-joint-meta",
                                    &jm) &&
          material_cache.setup(11, "physics-state-mpm-mechanism-cache",
                               cache) &&
          material_contact_meta.setup(
              1, "physics-state-mpm-mechanism-contact-meta", &cm) &&
          material_integration_settings.setup(
              2, "physics-state-mpm-mechanism-integration", integration) &&
          material_primal_settings.setup(
              1, "physics-state-mpm-mechanism-primal", &primal) &&
          material_joint_settings.setup(
              1, "physics-state-mpm-mechanism-joint-settings", &joint) &&
          material_contact_settings.setup(
              1, "physics-state-mpm-mechanism-contact-settings", &contact) &&
          material_step.setup({{1, 125}, {2, 1, 1, 4, 64, 8}, 64, 8},
                              boundary_velocities, history),
      "mechanism setup");
  const RigidSolveInput rigid{boundary_poses,
                              boundary_velocities,
                              boundary_properties,
                              material_edges,
                              material_definitions,
                              material_joint_meta,
                              material_cache,
                              material_contact_meta,
                              material_integration_settings,
                              material_primal_settings,
                              material_joint_settings,
                              material_contact_settings,
                              boundary_commit_gate};
  const MpmRigidInput input{
      points,           geometry,           settings,
      finish_settings,  metadata,           boundary_shapes,
      boundary_filters, boundary_materials, rigid};
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          particles : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + 36)),
          poses : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + 16)),
          velocity : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + 24)),
          history : Array.from(HEAPU32.subarray($3 >>> 2, ($3 >>> 2) + 20)),
          error : $4
        });
        window.__mpmAudit.begin();
      },
      packed.points.data(), poses, velocities, history, error);
#endif
  material_step.prepare(input);
  material_step.merge_errors(input);
  material_step.commit(input);
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult =
            ({testCase : $0, historyLabel : UTF8ToString($1)});
      },
      test_case, material_step.rigid().joint_history().label());
#else
  const auto state = read(points), pose = read(boundary_poses),
             velocity = read(boundary_velocities),
             hist = read(material_step.rigid().joint_history());
  const auto common = read(boundary_commit_gate)[0];
  require(common.x == 2 && common.y == (error ? 0 : 2) && common.z == error &&
              common.w == 1234,
          "mechanism common gate");
  if (error) {
    require(std::memcmp(state.data(), packed.points.data(), 144) == 0 &&
                std::memcmp(pose.data(), poses, 64) == 0 &&
                std::memcmp(velocity.data(), velocities, 96) == 0 &&
                std::memcmp(hist.data(), history, 80) == 0,
            "rejected mechanism state and joint history");
  } else {
    float z;
    std::memcpy(&z, &pose[0].z, 4);
    require(std::isfinite(z) && z <= 0 && z > -.001f, "bounded loaded body");
    require(std::memcmp(&pose[1], &poses[1], 16) == 0 &&
                std::memcmp(&pose[3], &poses[3], 16) == 0,
            "fixed anchor preserved");
    require(state[0].w == packed.points[0].w &&
                state[1].w == packed.points[1].w,
            "mechanism particle mass and volume");
    if (test_case == 74) {
      require(z < -1e-6f, "free material reaction");
      free_material_body_z = z;
    } else {
      require(free_material_body_z < -1e-6f &&
                  std::abs(z) < .5f * std::abs(free_material_body_z),
              "joint restrains material-driven body");
      float reaction;
      std::memcpy(&reaction, &hist[3].z, 4);
      // Only the loaded z axis gains penalty during the eight dual sweeps.
      float unloaded_penalty;
      std::memcpy(&unloaded_penalty, &hist[3].x, 4);
      require(reaction - unloaded_penalty > 4.f * std::abs(z) * 1e10f,
              "material-loaded joint receives repeated dual updates");
      reaction *= z;
      require(std::isfinite(reaction) && std::abs(reaction) > 1e-4f,
              "joint carries material reaction");
      require(std::memcmp(hist.data(), history, 80) != 0,
              "material load updates joint history");
    }
    std::printf("MPM mechanism displacement=%g free=%g\n", z,
                free_material_body_z);
  }
  std::printf("MPM mechanism case=%u error=%u passed\n", test_case, error);
  ++test_case;
#endif
}
