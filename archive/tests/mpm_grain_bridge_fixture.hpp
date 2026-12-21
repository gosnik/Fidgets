MpmGrainBridge grain_bridge;
Storage bridge_spheres, bridge_motion, bridge_rotation, bridge_material,
    bridge_ids, bridge_filters, bridge_geometry, bridge_meta, bridge_nodes,
    bridge_grid_meta, bridge_gate, bridge_bad_velocity;
void run_grain_bridge() {
  mpm_scene_world.shutdown();
  contact_solve.shutdown();
  grain_bridge.shutdown();
  const float radius = test_case == 110   ? .1f
                       : test_case == 116 ? .000001f
                                          : .2f;
  const float inertia = .4f * 2 * radius * radius;
  std::vector<Record> spheres{exchange_pack({.2f, .2f, 0}, radius),
                              {0x7fc00000u, 0, 0, 0}},
      motion{exchange_pack({}, 2),
             exchange_pack({}, test_case == 111 ? 1 : inertia),
             {0x7fc00000u, 17, 19, 23},
             {29, 31, 37, 41}},
      rotation{exchange_pack({}, test_case == 112 ? 0 : 1), {}}, mat(4),
      ids{{7, 1, 0, 0}, {8, test_case == 114 ? 1u : 0u, 0, 0}},
      filters(2, Record{1, UINT32_MAX, 0, 0}), nodes(27), bad_velocity(6);
  mat[1] = exchange_pack({.6f, 0, 0});
  nodes[13] = exchange_pack({.3f, 0, -1}, 1);
  bad_velocity[0] = {0x7fc00000u, 0, 0, 1};
  Record geometry_data[2]{exchange_pack({}, test_case == 116 ? .0000005f : .2f),
                          {3, 3, 3, 1}},
      meta{test_case == 113   ? 3u
           : test_case == 114 ? 1u
                              : 2u,
           0, 0, 123},
      grid_meta{27, 27, 0, 0}, gate{2, 2, test_case == 109 ? 8u : 0u, 321};
  const unsigned error = test_case == 109   ? 8u
                         : test_case == 113 ? 1u
                         : (test_case >= 110 && test_case <= 112) ||
                                 test_case == 115 || test_case == 116
                             ? 4194304u
                             : 0u;
  require(bridge_spheres.setup(2, "physics-state-mgb-source-spheres",
                               spheres.data()) &&
              bridge_motion.setup(4, "physics-state-mgb-source-motion",
                                  motion.data()) &&
              bridge_rotation.setup(2, "physics-state-mgb-source-rotation",
                                    rotation.data()) &&
              bridge_material.setup(4, "physics-state-mgb-source-material",
                                    mat.data()) &&
              bridge_ids.setup(2, "physics-state-mgb-source-ids", ids.data()) &&
              bridge_filters.setup(2, "physics-state-mgb-source-filters",
                                   filters.data()) &&
              bridge_geometry.setup(2, "physics-state-mgb-source-grid",
                                    geometry_data) &&
              bridge_meta.setup(1, "physics-state-mgb-source-meta", &meta) &&
              bridge_nodes.setup(27, "physics-state-mgb-source-nodes",
                                 nodes.data()) &&
              bridge_grid_meta.setup(1, "physics-state-mgb-grid-meta",
                                     &grid_meta) &&
              bridge_gate.setup(1, "physics-state-mgb-common", &gate) &&
              bridge_bad_velocity.setup(6, "physics-state-mgb-bad-velocity",
                                        bad_velocity.data()) &&
              grain_bridge.setup(2) &&
              contact_solve.setup(bridge_nodes, grain_bridge.velocities(), 32),
          "grain bridge setup");
  auto expected_motion = motion, expected_nodes = nodes;
  if (!error) {
    MpmRigidContact c;
    c.grid_mass = 1;
    c.grid_velocity = {.3f, 0, -1};
    c.body_mass = 2;
    c.body_center = {.2f, .2f, 0};
    c.point = {.2f, .2f, .2f};
    c.body_inertia = {inertia, inertia, inertia};
    c.friction = .6f;
    for (unsigned i = 0; i < 8; ++i) {
      const auto e = exchange_mpm_rigid(c);
      c.grid_velocity += e.grid_impulse;
      c.body_velocity += e.body_impulse / 2;
      c.body_angular_velocity += e.body_angular_impulse / inertia;
    }
    expected_nodes[13] = exchange_pack(c.grid_velocity, 1);
    expected_motion[0] = exchange_pack(c.body_velocity, 2);
    expected_motion[1] = exchange_pack(c.body_angular_velocity, inertia);
  }
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          motion : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + 16)),
          nodes : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + 108)),
          error : $2
        });
        window.__mpmAudit.begin();
      },
      expected_motion.data(), expected_nodes.data(), error);
#endif
  grain_bridge.pack(bridge_spheres, bridge_motion, bridge_rotation,
                    bridge_material, bridge_ids, bridge_geometry, bridge_meta);
  contact_solve.solve(bridge_geometry, grain_bridge.poses(),
                      grain_bridge.shapes(), bridge_filters,
                      grain_bridge.properties(), grain_bridge.materials(),
                      grain_bridge.metadata(), bridge_grid_meta, 8);
  contact_solve.merge_errors(bridge_gate);
  grain_bridge.prepare_scatter(test_case == 115 ? bridge_bad_velocity
                                                : contact_solve.body_velocity(),
                               bridge_motion, bridge_ids, bridge_gate);
  contact_solve.commit(bridge_gate);
  grain_bridge.commit(bridge_motion, bridge_gate);
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = {testCase : $0};
      },
      test_case);
#else
  require(read(bridge_gate)[0].z == error, "grain bridge common error");
  const auto actual_motion = read(bridge_motion),
             actual_nodes = read(bridge_nodes);
  for (unsigned i = 0; i < 4; ++i)
    for (unsigned k = 0; k < 4; ++k) {
      const auto *a = reinterpret_cast<const unsigned *>(&actual_motion[i]),
                 *b = reinterpret_cast<const unsigned *>(&expected_motion[i]);
      if (error || i >= 2 || k == 3)
        require(a[k] == b[k], "grain bridge preserved motion bits");
      else {
        float x, y;
        std::memcpy(&x, a + k, 4);
        std::memcpy(&y, b + k, 4);
        require(std::isfinite(x) && std::abs(x - y) < 2e-5f,
                "grain bridge CPU motion");
      }
    }
  for (unsigned i = 0; i < 27; ++i)
    for (unsigned k = 0; k < 4; ++k) {
      const auto *a = reinterpret_cast<const unsigned *>(&actual_nodes[i]),
                 *b = reinterpret_cast<const unsigned *>(&expected_nodes[i]);
      if (error || i != 13 || k == 3)
        require(a[k] == b[k], "grain bridge preserved grid bits");
      else {
        float x, y;
        std::memcpy(&x, a + k, 4);
        std::memcpy(&y, b + k, 4);
        require(std::isfinite(x) && std::abs(x - y) < 2e-5f,
                "grain bridge CPU grid");
      }
    }
  std::printf("MPM grain bridge case=%u error=%u passed\n", test_case, error);
  if (++test_case == 137)
    sapp_request_quit();
#endif
}
