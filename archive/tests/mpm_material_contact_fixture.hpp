MpmRigidStep material_step;
RigidSolve material_rigid;
Storage material_edges, material_definitions, material_joint_meta,
    material_cache, material_contact_meta, material_integration_settings,
    material_primal_settings, material_joint_settings,
    material_contact_settings;
void run_material_contact() {
  const bool wrapper = test_case >= 68;
  const bool gravity_case = test_case >= 71;
  const bool dynamic = test_case != 61 && test_case != 72;
  const avbd::float3 gravity_force =
      gravity_case ? avbd::float3{0, 0, -4} : avbd::float3{};
  material_step.shutdown();
  material_rigid.shutdown();
  contact_solve.shutdown();
  transfer.shutdown();
  MpmGridDescription desc;
  desc.size = {5, 5, 5};
  desc.spacing = .25f;
  MpmPoint point;
  point.position = {.5f, .5f, .5f};
  point.velocity = gravity_case ? avbd::float3{} : avbd::float3{0, 0, -1};
  point.mass = 1;
  point.rest_volume = .01f;
  point.material = {0, 0, 0};
  auto packed = pack_mpm(desc, {point});
  MpmDomain reference(desc, {point});
  reference.particle_to_grid(.001f);
  reference.update_grid(gravity_force);
  avbd::float3 body_v = dynamic ? gravity_force * .001f : avbd::float3{},
               body_w{}, center{.5f, .5f, 0};
  for (unsigned iteration = 0; iteration < 8; ++iteration) {
    avbd::float3 body_j{}, body_l{};
    for (unsigned i = 0; i < 125; ++i) {
      const auto node = reference.grid()[i];
      const auto position = reference.grid_position(i);
      if (node.mass == 0 || position.z != .25f)
        continue;
      MpmRigidContact c;
      c.grid_mass = node.mass;
      c.grid_velocity = node.velocity;
      c.body_mass = dynamic ? 2 : 0;
      c.body_velocity = body_v;
      c.body_angular_velocity = body_w;
      c.body_inertia = {3, 4, 5};
      c.body_center = center;
      c.point = position;
      c.normal = {0, 0, 1};
      c.friction = 0;
      const auto response = exchange_mpm_rigid(c);
      reference.apply_grid_impulse(i, response.grid_impulse / (dynamic ? 9.0f : 1.0f));
      body_j += response.body_impulse / (dynamic ? 9.0f : 1.0f);
      body_l += response.body_angular_impulse / (dynamic ? 9.0f : 1.0f);
    }
    if (dynamic) {
      body_v += body_j / 2.0f;
      body_w += inverse_inertia_multiply({3, 4, 5}, {0, 0, 0, 1}, body_l);
    }
  }
  reference.grid_to_particle();
  reference.commit();
  const auto expected = pack_mpm(desc, reference.points());
  Record poses[2]{exchange_pack(center), exchange_pack({}, 1)}, velocities[3]{},
      shape = exchange_pack({4, 4, .5f}), filter{1, UINT32_MAX, 0, 0},
      properties = exchange_pack({2, 3, 4}, 5), material{}, bm{1, 0, 0, 1234},
      mm{1, 0, 0, 4321}, step = exchange_pack({.001f, 0, 0}),
      finish = exchange_pack({(test_case == 64 || test_case == 66 ||
                               test_case == 70 || test_case == 73)
                                  ? -1.0f
                                  : 0.0f,
                              0, 0}),
      gate{41, 19, test_case == 63 ? 8u : 0u, 1234};
  if (gravity_case)
    step = exchange_pack({.001f, 0, 0}, -4);
  if (!dynamic)
    properties.x = 0;
  shape.w = 1;
  velocities[0].w = dynamic ? 1 : 0;
  const unsigned error =
      (test_case == 64 || test_case == 66 || test_case == 70 || test_case == 73)
          ? invalid_mpm_state
          : 0;
  const bool integrate = test_case >= 65;
  const unsigned rigid_error = test_case == 69   ? invalid_mpm_state
                               : test_case == 67 ? invalid_rigid_state
                                                 : 0;
  if (integrate) {
    gate.x = 1;
    gate.y = 0;
  }
  std::vector<Record> kicks(125), expected_body(velocities, velocities + 3);
  std::memcpy(&expected_body[0], &body_v, 12);
  std::memcpy(&expected_body[1], &body_w, 12);
  if (integrate)
    std::memcpy(&expected_body[2], &body_v, 12);
  Record expected_poses[2]{poses[0], poses[1]};
  if (integrate)
    expected_poses[0] = exchange_pack(center + body_v * .001f);

  require(
      points.setup(9, "physics-state-mpm-material-points",
                   packed.points.data()) &&
          geometry.setup(2, "physics-state-mpm-material-grid",
                         packed.grid.data()) &&
          settings.setup(1, "physics-state-mpm-material-settings", &step) &&
          finish_settings.setup(1, "physics-state-mpm-material-finish",
                                &finish) &&
          metadata.setup(1, "physics-state-mpm-material-input-meta", &mm) &&
          impulses.setup(125, "physics-state-mpm-material-kicks",
                         kicks.data()) &&
          boundary_poses.setup(2, "physics-state-mpm-material-poses", poses) &&
          boundary_velocities.setup(3, "physics-state-mpm-material-body",
                                    velocities) &&
          boundary_shapes.setup(1, "physics-state-mpm-material-shape",
                                &shape) &&
          boundary_filters.setup(1, "physics-state-mpm-material-filter",
                                 &filter) &&
          boundary_properties.setup(1, "physics-state-mpm-material-properties",
                                    &properties) &&
          boundary_materials.setup(1, "physics-state-mpm-material-friction",
                                   &material) &&
          boundary_body_meta.setup(1, "physics-state-mpm-material-body-meta",
                                   &bm) &&
          boundary_commit_gate.setup(1, "physics-state-mpm-material-common",
                                     &gate) &&
          (wrapper || (transfer.setup({1, 125}) &&
                       contact_solve.setup(transfer.velocities(),
                                           boundary_velocities, 64))),
      "material contact setup");
  if (integrate) {
    Record edges{}, definitions[3]{}, cache[11]{}, jm{1, 0, 0, 1234},
        cm{1, 0, 0, 4321};
    Record integration[2]{
        step,
        exchange_pack({.5f, 1e-7f, test_case == 67 ? 1e-6f : 100.0f}, 100)},
        primal = exchange_pack({.001f, 2, .5f}, 1e-5f),
        joint = exchange_pack({.95f, 1e6f, 1e6f}, .99f),
        contact = exchange_pack({.95f, 1e6f, .99f}, 1e-5f);
    if (test_case == 69) {
      integration[0] = exchange_pack({.002f, 0, 0});
      primal = exchange_pack({.002f, 2, .5f}, 1e-5f);
    }
    require(
        material_edges.setup(1, "physics-state-mpm-rigid-edges", &edges) &&
            material_definitions.setup(3, "physics-state-mpm-rigid-definitions",
                                       definitions) &&
            material_joint_meta.setup(1, "physics-state-mpm-rigid-joint-meta",
                                      &jm) &&
            material_cache.setup(11, "physics-state-mpm-rigid-cache", cache) &&
            material_contact_meta.setup(
                1, "physics-state-mpm-rigid-contact-meta", &cm) &&
            material_integration_settings.setup(
                2, "physics-state-mpm-rigid-integration", integration) &&
            material_primal_settings.setup(1, "physics-state-mpm-rigid-primal",
                                           &primal) &&
            material_joint_settings.setup(
                1, "physics-state-mpm-rigid-joint-settings", &joint) &&
            material_contact_settings.setup(
                1, "physics-state-mpm-rigid-contact-settings", &contact) &&
            (wrapper || material_rigid.setup({1, 1, 1, 4, 64, 8})),
        "MPM rigid solver setup");
  }
  const RigidSolveInput rigid_input{boundary_poses,
                                    wrapper ? boundary_velocities
                                            : contact_solve.body_velocity(),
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
  const MpmRigidInput step_input{
      points,           geometry,           settings,
      finish_settings,  metadata,           boundary_shapes,
      boundary_filters, boundary_materials, rigid_input};
  if (wrapper)
    require(material_step.setup({{1, 125}, {1, 1, 1, 4, 64, 8}, 64, 8},
                                boundary_velocities),
            "reusable MPM rigid step setup");
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          initial : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + 36)),
          particles : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + 36)),
          initialBody : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + 12)),
          body : Array.from(HEAPU32.subarray($3 >>> 2, ($3 >>> 2) + 12)),
          error : $4,
          contactError : $9,
          worldError : $5,
          integrate : $6,
          poses : Array.from(HEAPU32.subarray($7 >>> 2, ($7 >>> 2) + 8)),
          initialPoses : Array.from(HEAPU32.subarray($8 >>> 2, ($8 >>> 2) + 8))
        });
        window.__mpmAudit.begin();
      },
      packed.points.data(), expected.points.data(), velocities,
      expected_body.data(), error, error | gate.z | rigid_error, integrate,
      expected_poses, poses, test_case == 69 ? invalid_mpm_state : 0);
#endif
  if (wrapper) {
    material_step.prepare(step_input);
    material_step.merge_errors(step_input);
    material_step.commit(step_input);
  } else {
    transfer.scatter(points, geometry, settings, metadata);
    transfer.update_grid(settings, impulses);
    contact_solve.solve(geometry, boundary_poses, boundary_shapes,
                        boundary_filters, boundary_properties,
                        boundary_materials, boundary_body_meta,
                        transfer.metadata(), 8);
    if (integrate) {
      material_rigid.begin(rigid_input);
      material_rigid.iterate(rigid_input);
      material_rigid.prepare_finish(rigid_input);
    }
    transfer.reconstruct(points, geometry, settings, finish_settings,
                         &contact_solve.grid_velocity());
    contact_solve.merge_errors(boundary_commit_gate);
    transfer.merge_errors(boundary_commit_gate);
    if (integrate)
      material_rigid.commit(rigid_input);
    contact_solve.commit(boundary_commit_gate);
    transfer.commit(points, boundary_commit_gate);
  }
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0});
      },
      test_case);
#else
  const auto local = read(wrapper ? material_step.material().metadata()
                                  : transfer.metadata())[0],
             contact = read(wrapper ? material_step.contacts().metadata()
                                    : contact_solve.metadata())[0],
             common = read(boundary_commit_gate)[0];
  require(
      local.z == error &&
          contact.z == (test_case == 69 ? invalid_mpm_state : 0) &&
          common.z == (error | gate.z | rigid_error) && common.x == gate.x &&
          (!integrate ? common.y == 19 : common.y == (common.z ? 0u : 1u)) &&
          common.w == 1234,
      "material contact common acceptance");
  const auto actual = read(points), body = read(boundary_velocities);
  if (error || gate.z || rigid_error) {
    require(std::memcmp(actual.data(), packed.points.data(), 144) == 0 &&
                std::memcmp(body.data(), velocities, 48) == 0,
            "material rejection restores both participants");
  } else {
    const std::vector<Record> *a[]{&actual, &body};
    const std::vector<Record> *e[]{&expected.points, &expected_body};
    for (unsigned channel = 0; channel < 2; ++channel)
      for (unsigned i = 0; i < a[channel]->size(); ++i) {
        float x[4], y[4];
        std::memcpy(x, &(*a[channel])[i], 16);
        std::memcpy(y, &(*e[channel])[i], 16);
        for (unsigned k = 0; k < 4; ++k)
          require(std::isfinite(x[k]) &&
                      std::abs(x[k] - y[k]) < 3e-5f + 3e-5f * std::abs(y[k]),
                  "material contact CPU response");
      }
  }
  if (integrate) {
    const auto actual_pose = read(boundary_poses);
    if (error || gate.z || rigid_error)
      require(std::memcmp(actual_pose.data(), poses, 32) == 0,
              "rejected rigid poses preserved");
    else {
      float p[4];
      std::memcpy(p, &actual_pose[0], 16);
      require(std::abs(p[2] - (center.z + body_v.z * .001f)) < 2e-6f &&
                  (dynamic ? p[2] < center.z : p[2] == center.z),
              "material reaction advances rigid pose");
    }
  }
  std::printf("MPM material contact case=%u error=%u passed\n", test_case,
              error);
  ++test_case;
#endif
}
