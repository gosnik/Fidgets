MpmBoundaryCandidates boundary_stage;
MpmContactPack boundary_pack;
MpmContactRelax boundary_relax;
MpmContactReduce boundary_reduce;
MpmContactApply boundary_apply;
Storage boundary_commit_gate;
Storage boundary_velocities, boundary_properties, boundary_materials;
Storage boundary_nodes, boundary_geometry, boundary_poses, boundary_shapes,
    boundary_filters, boundary_body_meta, boundary_material_meta;
void run_boundary() {
  const unsigned bodies = test_case == 48 ? 129 : 1;
  std::vector<Record> nodes(27), poses(2 * bodies), shapes(bodies),
      filters(bodies, Record{1, UINT32_MAX, 0, 0}), expected_pairs,
      expected_normals;
  nodes[13] = exchange_pack({}, 1);
  if (test_case != 39)
    nodes[14] = exchange_pack({}, 1);
  std::vector<avbd::float3> centers;
  for (unsigned i = 0; i < bodies; ++i) {
    avbd::float3 center{.2f + .001f * i, .2f, 0};
    avbd::quat q{0, 0, 0, 1};
    unsigned kind =
        test_case == 38 || test_case == 39 || test_case == 43 ? 1 : 0;
    avbd::float3 size =
        kind ? avbd::float3{.4f, .4f, .2f} : avbd::float3{.3f, .3f, .3f};
    if (test_case == 39) {
      q = {0, .2588190451f, 0, .9659258263f};
      center = {.125f, .2f, .0700961894f};
    }
    if (test_case == 43) {
      center = {.2f, .2f, .2f};
      size = {2, 2, 2};
    }
    if (test_case == 42)
      kind = 2;
    if (test_case == 44)
      q = {};
    poses[i] = exchange_pack(center);
    poses[bodies + i] = exchange_pack({q.x, q.y, q.z}, q.w);
    shapes[i] = exchange_pack(size);
    shapes[i].w = kind;
    centers.push_back(center);
  }
  if (test_case == 40)
    filters[0].y = 0;
  if (test_case == 41)
    for (auto &node : nodes)
      node = {};
  if (test_case == 47)
    nodes[13].w = 0x7fc00000u;
  unsigned error = test_case == 43                      ? mpm_step_exceeded
                   : test_case == 44 || test_case == 47 ? invalid_mpm_state
                   : test_case == 45                    ? capacity_exceeded
                   : test_case == 46                    ? 8u
                                                        : 0;
  if (!error && test_case != 40 && test_case != 41 && test_case != 42) {
    for (unsigned node : {13u, 14u})
      for (unsigned body = 0; body < bodies; ++body) {
        if (node == 14 && test_case == 39)
          continue;
        const avbd::float3 point{float(node % 3) * .2f,
                                 float(node / 3 % 3) * .2f,
                                 float(node / 9) * .2f};
        avbd::float3 normal{0, 0, 1};
        float distance = .1f;
        if (test_case == 39) {
          normal = {.5f, 0, .8660254038f};
          distance = .05f;
        } else if (test_case != 38) {
          const auto delta = point - centers[body];
          const float radius = avbd::length(delta);
          normal = delta / radius;
          distance = radius - .15f;
        }
        if (distance <= .1f) {
          expected_pairs.push_back({node, body, node * bodies + body, 1});
          expected_normals.push_back(exchange_pack(normal, distance));
        }
      }
  }
  std::vector<Record> velocities(3 * bodies), properties(bodies),
      materials(bodies), packed(256 * 8);
  for (unsigned i = 0; i < bodies; ++i) {
    velocities[i] = exchange_pack({.1f, .2f, .3f});
    velocities[i].w = (test_case == 38 || test_case == 39) ? 1 : i % 3;
    velocities[bodies + i] = exchange_pack({.4f, .5f, .6f});
    properties[i] = exchange_pack({2, 3, 4}, 5);
    materials[i] = exchange_pack({.7f, 0, 0});
  }
  for (unsigned i = 0; i < expected_pairs.size(); ++i) {
    const auto pair = expected_pairs[i];
    const unsigned body = pair.y, mode = velocities[body].w;
    packed[8 * i] = nodes[pair.x];
    packed[8 * i + 1] =
        mode ? exchange_pack({.1f, .2f, .3f}, mode == 1 ? 2.0f : 0.0f)
             : Record{};
    packed[8 * i + 2] =
        exchange_pack(mode ? avbd::float3{.4f, .5f, .6f} : avbd::float3{}, .7f);
    packed[8 * i + 3] = poses[body];
    packed[8 * i + 4] =
        exchange_pack({float(pair.x % 3) * .2f, float(pair.x / 3 % 3) * .2f,
                       float(pair.x / 9) * .2f});
    packed[8 * i + 5] = expected_normals[i];
    packed[8 * i + 5].w = 0;
    packed[8 * i + 6] = mode == 1 ? exchange_pack({3, 4, 5}) : Record{};
    packed[8 * i + 7] = poses[bodies + body];
  }
  require(boundary_pack.setup(256) &&
              boundary_velocities.setup(3 * bodies,
                                        "physics-state-mpm-boundary-velocities",
                                        velocities.data()) &&
              boundary_properties.setup(bodies,
                                        "physics-state-mpm-boundary-properties",
                                        properties.data()) &&
              boundary_materials.setup(bodies,
                                       "physics-state-mpm-boundary-materials",
                                       materials.data()),
          "contact packing setup");
  std::vector<Record> impulses(3 * 256);
  for (unsigned i = 0; i < expected_pairs.size(); ++i) {
    auto field = [&](unsigned k) {
      avbd::float3 v;
      std::memcpy(&v, &packed[8 * i + k], 12);
      return v;
    };
    auto scalar = [&](unsigned k) {
      float v;
      std::memcpy(&v, &packed[8 * i + k].w, 4);
      return v;
    };
    MpmRigidContact c;
    c.grid_velocity = field(0);
    c.grid_mass = scalar(0);
    c.body_velocity = field(1);
    c.body_mass = scalar(1);
    c.body_angular_velocity = field(2);
    c.friction = scalar(2);
    c.body_center = field(3);
    c.point = field(4);
    c.normal = field(5);
    c.body_inertia = field(6);
    const auto q = field(7);
    c.body_rotation = {q.x, q.y, q.z, scalar(7)};
    const auto response = exchange_mpm_rigid(c);
    impulses[3 * i] =
        exchange_pack(response.grid_impulse, response.normal_impulse);
    impulses[3 * i + 1] =
        exchange_pack(response.body_impulse, float(response.dissipation));
    impulses[3 * i + 2] = exchange_pack(response.body_angular_impulse,
                                        float(response.boundary_work));
  }
  Record common_gate{41, 19, test_case == 38 ? 8u : 0u, 1234};
  require(boundary_commit_gate.setup(1, "physics-state-mpm-contact-common-gate",
                                     &common_gate),
          "common gate setup");
  require(boundary_apply.setup(27, bodies), "trial application setup");
  require(boundary_reduce.setup(256, 27, bodies), "reduction setup");
  require(boundary_relax.setup(256, 27, bodies), "relaxation setup");
  require(exchange_stage.setup(256), "discovered exchange setup");
  Record grid[2]{exchange_pack({}, .2f), Record{3, 3, 3, 1}},
      bm{test_case == 45 ? bodies + 1 : bodies, 0, 0, 1234},
      mm{27, 0, test_case == 46 ? 8u : 0u, 1234};
  require(
      boundary_stage.setup(27, bodies) &&
          boundary_nodes.setup(27, "physics-state-mpm-boundary-fixture-nodes",
                               nodes.data()) &&
          boundary_geometry.setup(2, "physics-state-mpm-boundary-fixture-grid",
                                  grid) &&
          boundary_poses.setup(2 * bodies,
                               "physics-state-mpm-boundary-fixture-poses",
                               poses.data()) &&
          boundary_shapes.setup(bodies,
                                "physics-state-mpm-boundary-fixture-shapes",
                                shapes.data()) &&
          boundary_filters.setup(bodies,
                                 "physics-state-mpm-boundary-fixture-filters",
                                 filters.data()) &&
          boundary_body_meta.setup(
              1, "physics-state-mpm-boundary-fixture-body-meta", &bm) &&
          boundary_material_meta.setup(
              1, "physics-state-mpm-boundary-fixture-material-meta", &mm),
      "boundary setup");
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          velocities : Array.from(HEAPU32.subarray($9 >>> 2, ($9 >>> 2) + $10)),
          pairs : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1)),
          normals : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $1)),
          impulses : Array.from(HEAPU32.subarray($8 >>> 2, ($8 >>> 2) + 3072)),
          packed : Array.from(HEAPU32.subarray($7 >>> 2, ($7 >>> 2) + 8192)),
          committed : $11,
          worldError : $12,
          error : $3,
          nodes : Array.from(HEAPU32.subarray($4 >>> 2, ($4 >>> 2) + 108)),
          poses : Array.from(HEAPU32.subarray($5 >>> 2, ($5 >>> 2) + $6))
        });
        window.__mpmAudit.begin();
      },
      expected_pairs.data(), expected_pairs.size() * 4, expected_normals.data(),
      error, nodes.data(), poses.data(), poses.size() * 4, packed.data(),
      impulses.data(), velocities.data(), velocities.size() * 4,
      test_case == 48, error | common_gate.z);
#endif
  const auto *result = &boundary_stage.build(
      boundary_nodes, boundary_geometry, boundary_poses, boundary_shapes,
      boundary_filters, boundary_body_meta, boundary_material_meta);
  result = &boundary_stage.build(
      boundary_nodes, boundary_geometry, boundary_poses, boundary_shapes,
      boundary_filters, boundary_body_meta, boundary_material_meta);
  for (unsigned repeat = 0; repeat < 2; ++repeat)
    boundary_pack.pack(*result, boundary_stage.normals(),
                       boundary_stage.metadata(), boundary_nodes,
                       boundary_geometry, boundary_poses, boundary_velocities,
                       boundary_properties, boundary_materials);
  exchange_stage.evaluate(boundary_pack.contacts(), boundary_pack.metadata());
  boundary_relax.relax(*result, boundary_pack.metadata(),
                       exchange_stage.output(), boundary_velocities);
  boundary_relax.prepare_degrees(*result, boundary_stage.metadata(), boundary_velocities);
  boundary_relax.relax(*result, boundary_pack.metadata(),
                       exchange_stage.output(), boundary_velocities);
  boundary_reduce.reduce(*result, boundary_pack.metadata(),
                         boundary_relax.output());
  boundary_reduce.prepare_order(*result, boundary_stage.metadata());
  boundary_reduce.reduce(*result, boundary_pack.metadata(),
                         boundary_relax.output());
  for (unsigned repeat = 0; repeat < 2; ++repeat)
    boundary_apply.propose(boundary_nodes, boundary_poses, boundary_velocities,
                           boundary_properties, boundary_reduce.linear(),
                           boundary_reduce.angular(), boundary_pack.metadata());
  bool premature = false;
  try {
    boundary_apply.commit(boundary_nodes, boundary_velocities,
                          boundary_pack.metadata(), boundary_commit_gate);
  } catch (const std::invalid_argument &) {
    premature = true;
  }
  require(premature, "unmerged commit rejected");
  boundary_apply.merge_errors(boundary_pack.metadata(), boundary_commit_gate);
  boundary_apply.merge_errors(boundary_pack.metadata(), boundary_commit_gate);
  if (test_case != 37 && test_case != 39) {
    boundary_apply.commit(boundary_nodes, boundary_velocities,
                          boundary_pack.metadata(), boundary_commit_gate);
    bool duplicate = false;
    try {
      boundary_apply.commit(boundary_nodes, boundary_velocities,
                            boundary_pack.metadata(), boundary_commit_gate);
    } catch (const std::invalid_argument &) {
      duplicate = true;
    }
    require(duplicate, "duplicate commit rejected");
  }
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0, label : UTF8ToString($1)});
      },
      test_case, result->label());
#else
  const auto actual_nodes = read(boundary_nodes);
  const auto actual_poses = read(boundary_poses);
  if (test_case != 48)
    require(std::memcmp(actual_nodes.data(), nodes.data(),
                        nodes.size() * sizeof(Record)) == 0,
            "boundary grid source preserved");
  require(std::memcmp(actual_poses.data(), poses.data(),
                      poses.size() * sizeof(Record)) == 0,
          "boundary rigid source preserved");
  const auto pack_meta = read(boundary_pack.metadata())[0];
  require(pack_meta.z == error &&
              pack_meta.x == (error ? 0 : expected_pairs.size()),
          "packed metadata");
  if (!error) {
    const auto actual = read(boundary_pack.contacts());
    for (unsigned i = 0; i < packed.size(); ++i) {
      float a[4], b[4];
      std::memcpy(a, &actual[i], 16);
      std::memcpy(b, &packed[i], 16);
      for (unsigned k = 0; k < 4; ++k)
        require(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < 2e-5f,
                "packed contact field");
    }
  }
  require(pack_meta.y == (error ? 0 : expected_pairs.size()),
          "discovered exchange valid count");
  if (!error) {
    const auto actual = read(exchange_stage.output());
    for (unsigned i = 0; i < impulses.size(); ++i) {
      float a[4], b[4];
      std::memcpy(a, &actual[i], 16);
      std::memcpy(b, &impulses[i], 16);
      for (unsigned k = 0; k < 4; ++k)
        require(std::isfinite(a[k]) &&
                    std::abs(a[k] - b[k]) < 3e-5f + 3e-5f * std::abs(b[k]),
                "discovered exchange response");
    }
  }
  const auto relaxed = read(boundary_relax.output());
  std::vector<unsigned> grid_degree(27), body_degree(bodies);
  for (const auto pair : expected_pairs) {
    ++grid_degree[pair.x];
    if(velocities[pair.y].w!=0u)++body_degree[pair.y];
  }
  for (unsigned i = 0; i < 256; ++i) {
    const float weight =
        i < expected_pairs.size()
            ? 1.0f / float(std::max(grid_degree[expected_pairs[i].x],
                                    body_degree[expected_pairs[i].y]))
            : 0.0f;
    for (unsigned k = 0; k < 3; ++k) {
      float a[4], b[4];
      std::memcpy(a, &relaxed[3 * i + k], 16);
      std::memcpy(b, &impulses[3 * i + k], 16);
      for (unsigned j = 0; j < 4; ++j)
        require(std::isfinite(a[j]) &&
                    std::abs(a[j] - b[j] * weight) <
                        3e-5f + 3e-5f * std::abs(b[j] * weight),
                "relaxed response");
    }
  }
  std::vector<float> sum_linear((27 + bodies) * 4),
      sum_angular((27 + bodies) * 4);
  for (unsigned i = 0; i < expected_pairs.size(); ++i) {
    const auto pair = expected_pairs[i];
    float a[12];
    std::memcpy(a, &relaxed[3 * i], 48);
    for (unsigned k = 0; k < 4; ++k) {
      sum_linear[4 * pair.x + k] += a[k];
      sum_linear[4 * (27 + pair.y) + k] += a[4 + k];
      sum_angular[4 * (27 + pair.y) + k] += a[8 + k];
    }
  }
  const auto reduced_linear = read(boundary_reduce.linear()),
             reduced_angular = read(boundary_reduce.angular());
  for (unsigned i = 0; i < sum_linear.size(); ++i) {
    float a, b;
    std::memcpy(
        &a, reinterpret_cast<const char *>(reduced_linear.data()) + 4 * i, 4);
    std::memcpy(
        &b, reinterpret_cast<const char *>(reduced_angular.data()) + 4 * i, 4);
    require(std::isfinite(a) && std::isfinite(b) &&
                std::abs(a - sum_linear[i]) <
                    2e-5f + 2e-5f * std::abs(sum_linear[i]) &&
                std::abs(b - sum_angular[i]) <
                    2e-5f + 2e-5f * std::abs(sum_angular[i]),
            "owner impulse reduction");
  }
  auto trial_nodes = nodes, trial_bodies = velocities;
  if (!error) {
    for (unsigned i = 0; i < 27; ++i) {
      float v[4], j[4];
      std::memcpy(v, &nodes[i], 16);
      std::memcpy(j, &reduced_linear[i], 16);
      if (v[3] > 0) {
        for (unsigned k = 0; k < 3; ++k)
          v[k] += j[k] / v[3];
        std::memcpy(&trial_nodes[i], v, 16);
      }
    }
    for (unsigned i = 0; i < bodies; ++i)
      if (velocities[i].w == 1) {
        avbd::float3 v, w, j, l;
        avbd::quat q;
        std::memcpy(&v, &velocities[i], 12);
        std::memcpy(&w, &velocities[bodies + i], 12);
        std::memcpy(&j, &reduced_linear[27 + i], 12);
        std::memcpy(&l, &reduced_angular[27 + i], 12);
        std::memcpy(&q, &poses[bodies + i], 16);
        v += j / 2.0f;
        w += inverse_inertia_multiply({3, 4, 5}, q, l);
        std::memcpy(&trial_bodies[i], &v, 12);
        std::memcpy(&trial_bodies[bodies + i], &w, 12);
      }
  }
  const auto actual_grid = read(boundary_apply.grid_velocity()),
             actual_body = read(boundary_apply.body_velocity()),
             source_body = read(boundary_velocities);
  if (test_case != 48)
    require(std::memcmp(source_body.data(), velocities.data(),
                        velocities.size() * 16) == 0,
            "rigid source velocities preserved");
  const std::vector<Record> *expected_trial[]{&trial_nodes, &trial_bodies};
  const std::vector<Record> *actual_trial[]{&actual_grid, &actual_body};
  for (unsigned channel = 0; channel < 2; ++channel)
    for (unsigned i = 0; i < expected_trial[channel]->size(); ++i) {
      float a[4], b[4];
      std::memcpy(a, &(*actual_trial[channel])[i], 16);
      std::memcpy(b, &(*expected_trial[channel])[i], 16);
      for (unsigned k = 0; k < 4; ++k) {
        if (error || k == 3)
          require(reinterpret_cast<const unsigned *>(a)[k] ==
                      reinterpret_cast<const unsigned *>(b)[k],
                  "trial preserved bits");
        else
          require(std::isfinite(a[k]) &&
                      std::abs(a[k] - b[k]) < 2e-5f + 2e-5f * std::abs(b[k]),
                  "trial velocity response");
      }
    }
  if (test_case == 38)
    require(std::memcmp(actual_grid.data(), nodes.data(), nodes.size() * 16) !=
                    0 &&
                std::memcmp(actual_body.data(), velocities.data(),
                            velocities.size() * 16) != 0,
            "external gate rejects nontrivial proposals");
  const auto common = read(boundary_commit_gate)[0];
  require(common.x == 41 && common.y == 19 &&
              common.z == (error | common_gate.z) && common.w == 1234,
          "common contact gate preserved and merged");
  if (test_case == 48) {
    require(std::memcmp(actual_nodes.data(), actual_grid.data(),
                        nodes.size() * 16) == 0 &&
                std::memcmp(source_body.data(), actual_body.data(),
                            velocities.size() * 16) == 0,
            "both states published from trials");
  }
  const auto meta = read(boundary_stage.metadata())[0];
  require(meta.z == error, "boundary error gate");
  if (!error) {
    require(meta.y == expected_pairs.size(), "boundary candidate count");
    const auto actual = read(*result), normals = read(boundary_stage.normals());
    for (unsigned i = 0; i < meta.y; ++i) {
      require(std::memcmp(&actual[i], &expected_pairs[i], 16) == 0,
              "boundary stable owner pair");
      float a[4], b[4];
      std::memcpy(a, &normals[actual[i].z], 16);
      std::memcpy(b, &expected_normals[i], 16);
      for (unsigned k = 0; k < 4; ++k)
        require(std::isfinite(a[k]) && std::abs(a[k] - b[k]) < 2e-5f,
                "boundary normal/distance");
    }
  }
  std::printf("MPM boundary case=%u contacts=%u error=%u passed\n", test_case,
              meta.y, meta.z);
  ++test_case;
#endif
}
