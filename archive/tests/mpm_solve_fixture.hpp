MpmContactSolve contact_solve;
void run_contact_solve() {
  // Release the standalone pipeline before allocating the composed pipeline.
  boundary_apply.shutdown();
  boundary_reduce.shutdown();
  boundary_relax.shutdown();
  boundary_pack.shutdown();
  boundary_stage.shutdown();
  exchange_stage.shutdown();
  transfer.shutdown();
  std::vector<Record> nodes(27), velocities(6), poses(4), shapes(2),
      filters(2, Record{1, UINT32_MAX, 0, 0}),
      properties(2, exchange_pack({2, 3, 4}, 5)), materials(2);
  nodes[13] = exchange_pack({0, 0, -1}, 1);
  for (unsigned i = 0; i < 2; ++i) {
    velocities[i].w = 1;
    poses[i] = exchange_pack({.2f, .2f, 0});
    poses[2 + i] = exchange_pack({}, 1);
    shapes[i] = exchange_pack({.3f, .3f, .3f});
  }
  const bool driven = test_case >= 98;
  if (driven)
    for (unsigned i = 0; i < 2; ++i)
      velocities[i] = exchange_pack({0, 0, .2f}), velocities[i].w = 2;
  if (test_case == 100)
    for (unsigned i = 0; i < 2; ++i) {
      poses[i] = exchange_pack({.1f, .2f, 0});
      shapes[i] = exchange_pack({.6f, .6f, .3f});
      shapes[i].w = 1;
    }
  if (test_case == 60) {
    poses[0] = exchange_pack({.2f, .2f, .2f});
    shapes[0] = exchange_pack({2, 2, 2});
    shapes[0].w = 1;
  }
  Record geometry_data[2]{exchange_pack({}, .2f), Record{3, 3, 3, 1}},
      bm{2, 0, 0, 1234}, mm{27, 0, test_case == 59 ? 8u : 0u, 4321},
      gate{41, 19, test_case == 58 ? 8u : 0u, 1234};
  const unsigned iterations = test_case == 56 ? 1 : 8,
                 error = test_case == 59   ? 8u
                         : test_case == 60 ? mpm_step_exceeded
                                           : 0u;
  const Record reaction_reject{0, 0, 8, 0};
  require(
      boundary_nodes.setup(27, "physics-state-mpm-solve-nodes", nodes.data()) &&
          boundary_velocities.setup(6, "physics-state-mpm-solve-velocities",
                                    velocities.data()) &&
          boundary_poses.setup(4, "physics-state-mpm-solve-poses",
                               poses.data()) &&
          boundary_shapes.setup(2, "physics-state-mpm-solve-shapes",
                                shapes.data()) &&
          boundary_filters.setup(2, "physics-state-mpm-solve-filters",
                                 filters.data()) &&
          boundary_properties.setup(2, "physics-state-mpm-solve-properties",
                                    properties.data()) &&
          boundary_materials.setup(2, "physics-state-mpm-solve-materials",
                                   materials.data()) &&
          boundary_geometry.setup(2, "physics-state-mpm-solve-geometry",
                                  geometry_data) &&
          boundary_body_meta.setup(1, "physics-state-mpm-solve-body-meta",
                                   &bm) &&
          boundary_material_meta.setup(
              1, "physics-state-mpm-solve-material-meta", &mm) &&
          boundary_commit_gate.setup(1, "physics-state-mpm-solve-common",
                                     &gate) &&
          contact_solve.setup(boundary_nodes, boundary_velocities, 64) &&
          failed_gate.setup(1, "physics-state-mpm-reaction-reject", &reaction_reject),
      "composed contact setup");
  float grid_v = -1, body_v = driven ? .2f : 0;
  for (unsigned i = 0; i < iterations; ++i) {
    const float impulse = std::max(0.0f, (body_v - grid_v) / (driven ? 1.0f : 1.5f)) * .5f;
    grid_v += 2 * impulse;
    if (!driven) body_v -= impulse / 2;
  }
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          nodes : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + 108)),
          velocities : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + 24)),
          error : $2,
          worldError : $3,
          gridV : $4,
          bodyV : $5
        });
        window.__mpmAudit.begin();
      },
      nodes.data(), velocities.data(), error, error | gate.z, grid_v, body_v);
#endif
  contact_solve.solve(boundary_geometry, boundary_poses, boundary_shapes,
                      boundary_filters, boundary_properties, boundary_materials,
                      boundary_body_meta, boundary_material_meta, iterations);
  contact_solve.merge_errors(boundary_commit_gate);
  contact_solve.commit(boundary_commit_gate);
  if (driven && test_case != 100) {
    contact_solve.solve(boundary_geometry, boundary_poses, boundary_shapes,
                        boundary_filters, boundary_properties, boundary_materials,
                        boundary_body_meta, boundary_material_meta, iterations);
    const auto &second_gate = test_case == 98 ? failed_gate : boundary_commit_gate;
    contact_solve.merge_errors(second_gate);
    contact_solve.commit(second_gate);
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
  const auto state = read(boundary_nodes), body = read(boundary_velocities),
             local = read(contact_solve.metadata()),
             common = read(boundary_commit_gate);
  require(local[0].z == error && common[0].z == (error | gate.z) &&
              common[0].x == 41 && common[0].y == 19 && common[0].w == 1234,
          "composed contact gate");
  if (error || gate.z) {
    require(std::memcmp(state.data(), nodes.data(), nodes.size() * 16) == 0 &&
                std::memcmp(body.data(), velocities.data(),
                            velocities.size() * 16) == 0,
            "composed rejection preserved sources");
  } else {
    float v, w;
    std::memcpy(&v, &state[13].z, 4);
    for (unsigned i = 0; i < 2; ++i) {
      std::memcpy(&w, &body[i].z, 4);
      require(std::abs(w - body_v) < 2e-5f, "refreshed body response");
    }
    require(std::abs(v - grid_v) < 2e-5f, "refreshed grid response");
  }
  const auto reactions = read(contact_solve.boundary_reactions());
  for (unsigned i = 0; i < 2; ++i) {
    float r[8]; std::memcpy(r, &reactions[2*i], sizeof(r));
    for (float v : r) require(std::isfinite(v), "finite boundary reaction");
    const float expected_j = test_case == 99 || error || gate.z ? 0 : driven ? -.6f : 2 * body_v;
    require(std::abs(r[2] - expected_j) < 2e-5f, "summed boundary impulse / rejection history");
    for (unsigned k : {0u, 1u, 4u, 6u})
      require(std::abs(r[k]) < 2e-5f, "symmetric reaction components");
    require(std::abs(r[5] - (test_case == 100 ? .06f : 0.0f)) < 2e-5f,
            "off-centre boundary torque");
    require(r[3] >= 0, "nonnegative contact dissipation bound");
    require(std::abs(r[7] - ((test_case == 98 || test_case == 100) ? .12f : 0.0f)) < 2e-5f,
            "prescribed boundary work");
    if (test_case == 98 || test_case == 100) require(std::abs(r[3] - .36f) < 2e-5f, "driven dissipation balance");
  }
  std::printf("MPM solve case=%u iterations=%u error=%u passed\n", test_case,
              iterations, error);
  ++test_case;
#endif
}
