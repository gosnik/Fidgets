Storage energy_linear, energy_angular;
void run_energy() {
  std::vector<Record> nodes(27), poses(2), velocities(3), linear(28),
      angular(28);
  nodes[0] =
      exchange_pack(test_case == 50 || test_case == 55 ? avbd::float3{-2, 0, 0}
                                                       : avbd::float3{},
                    1);
  poses[1] = exchange_pack({}, 1);
  velocities[0].w = 1;
  linear[0] = exchange_pack({1, 0, 0});
  linear[27] = exchange_pack({-1, 0, 0});
  if (test_case == 51) {
    velocities[0] = exchange_pack({1, 0, 0});
    velocities[0].w = 2;
    angular[27] = exchange_pack({}, 1);
  }
  if (test_case == 52)
    linear[27].w = exchange_pack({}, -1).w;
  if (test_case == 53)
    angular[27].w = 0x7fc00000u;
  if (test_case == 54)
    nodes[0].w = 0x7fc00000u;
  if (test_case == 55)
    linear[27].w = exchange_pack({}, 2).w;
  const unsigned error = test_case == 49 || test_case == 55 ? mpm_step_exceeded
                         : test_case == 52 || test_case == 53
                             ? invalid_mpm_state
                         : test_case == 54 ? 8u
                                           : 0u;
  Record properties = exchange_pack({2, 3, 4}, 5),
         metadata{1, 1, test_case == 54 ? 8u : 0u, 1234},
         common{41, 19, 0, 4321};
  require(
      boundary_apply.setup(27, 1) &&
          boundary_nodes.setup(27, "physics-state-mpm-energy-nodes",
                               nodes.data()) &&
          boundary_poses.setup(2, "physics-state-mpm-energy-poses",
                               poses.data()) &&
          boundary_velocities.setup(3, "physics-state-mpm-energy-velocities",
                                    velocities.data()) &&
          boundary_properties.setup(1, "physics-state-mpm-energy-properties",
                                    &properties) &&
          energy_linear.setup(28, "physics-state-mpm-energy-linear",
                              linear.data()) &&
          energy_angular.setup(28, "physics-state-mpm-energy-angular",
                               angular.data()) &&
          exchange_metadata.setup(1, "physics-state-mpm-energy-meta",
                                  &metadata) &&
          boundary_commit_gate.setup(1, "physics-state-mpm-energy-common",
                                     &common),
      "energy fixture setup");
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          nodes : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + 108)),
          velocities : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + 12)),
          error : $2
        });
        window.__mpmAudit.begin();
      },
      nodes.data(), velocities.data(), error);
#endif
  boundary_apply.propose(boundary_nodes, boundary_poses, boundary_velocities,
                         boundary_properties, energy_linear, energy_angular,
                         exchange_metadata);
  boundary_apply.merge_errors(exchange_metadata, boundary_commit_gate);
  boundary_apply.commit(boundary_nodes, boundary_velocities, exchange_metadata,
                        boundary_commit_gate);
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0});
      },
      test_case);
#else
  const auto status = read(exchange_metadata)[0],
             gate = read(boundary_commit_gate)[0];
  require(status.x == 1 && status.y == (error ? 0 : 1) && status.z == error &&
              status.w == 1234,
          "energy acceptance");
  require(gate.x == 41 && gate.y == 19 && gate.z == error && gate.w == 4321,
          "energy common gate");
  const auto actual_nodes = read(boundary_nodes),
             actual_body = read(boundary_velocities);
  const auto expected_nodes =
                 error ? nodes : read(boundary_apply.grid_velocity()),
             expected_body =
                 error ? velocities : read(boundary_apply.body_velocity());
  require(std::memcmp(actual_nodes.data(), expected_nodes.data(),
                      nodes.size() * 16) == 0 &&
              std::memcmp(actual_body.data(), expected_body.data(),
                          velocities.size() * 16) == 0,
          "energy gated source publication");
  if (!error)
    require(std::memcmp(actual_nodes.data(), nodes.data(), nodes.size() * 16) !=
                0,
            "accepted energy response changes state");
  std::printf("MPM energy case=%u error=%u passed\n", test_case, error);
  ++test_case;
#endif
}
