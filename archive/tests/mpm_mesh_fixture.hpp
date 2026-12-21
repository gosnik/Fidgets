MpmSurfaceMesh surface_mesh;
Storage mesh_field, mesh_field_metadata, mesh_geometry;
void run_surface_mesh() {
  surface_field.shutdown();
  surface_mesh.shutdown();
  const unsigned d = test_case == 89 || test_case == 94 ? 3 : 2, n = d * d * d,
                 capacity = 12 * (d - 1) * (d - 1) * (d - 1);
  const float iso = test_case == 89   ? 1.2f
                    : test_case == 94 ? .5f
                                      : .4f,
              spacing = 1.f / float(d - 1);
  const unsigned error = test_case == 91 ? nonfinite_value
                         : test_case == 92 || test_case == 93
                             ? invalid_mpm_state
                             : 0;
  const double expected_area = test_case >= 90 && test_case <= 93 ? 0
                               : test_case == 89 ? std::sqrt(3.0) * .66
                                                 : 1;
  std::vector<Record> input(n);
  for (unsigned i = 0; i < n; ++i) {
    const float x = float(i % d) * spacing, y = float((i / d) % d) * spacing,
                z = float(i / (d * d)) * spacing;
    const float v[4]{test_case == 90   ? 0
                     : test_case == 89 ? x + y + z
                                       : x,
                     test_case == 94 ? 0.f : 1.f, test_case == 89 ? 1.f : 0.f,
                     test_case == 89 ? 1.f : 0.f};
    std::memcpy(&input[i], v, 16);
  }
  if (test_case == 92)
    input[0].x = 0x7fc00000u;
  Record geometry[3]{};
  const float location[]{0, 0, 0, spacing};
  std::memcpy(&geometry[0], location, 16);
  geometry[1] = {test_case == 93 ? d + 1 : d, d, d, 0};
  const Record metadata{n, n, test_case == 91 ? unsigned(nonfinite_value) : 0,
                        0};
  require(!surface_mesh.setup({128, 128, 128}, iso),
          "mesh bounded output capacity");
  require(!surface_mesh.setup({d, d, d}, 0), "mesh positive isovalue");
  require(surface_mesh.setup({d, d, d}, iso) &&
              mesh_field.setup(n, "physics-state-mesh-fixture-field",
                               input.data()) &&
              mesh_field_metadata.setup(
                  1, "physics-state-mesh-fixture-metadata", &metadata) &&
              mesh_geometry.setup(3, "physics-state-mesh-fixture-geometry",
                                  geometry),
          "surface mesh setup");
  bool rejected = false;
  try {
    surface_mesh.build(mesh_field, surface_mesh.metadata(), mesh_geometry);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "mesh workspace alias rejected");
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          initial : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4)),
          capacity : $2,
          error : $3,
          area : $4,
          iso : $5,
          diagonal : $6
        });
        window.__mpmAudit.begin();
      },
      input.data(), n, capacity, error, expected_area, iso, test_case == 89);
#endif
  surface_mesh.build(mesh_field, mesh_field_metadata, mesh_geometry);
  surface_mesh.build(mesh_field, mesh_field_metadata, mesh_geometry);
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0});
      },
      test_case);
#else
  const auto output = read(surface_mesh.vertices()),
             meta = read(surface_mesh.metadata()), source = read(mesh_field);
  require(meta[0].x == capacity && meta[0].z == error && meta[0].y <= capacity,
          "mesh metadata");
  require(std::memcmp(source.data(), input.data(), n * 16) == 0,
          "mesh input preserved");
  const unsigned triangles = meta[0].y;
  require(error               ? triangles == 0
          : expected_area > 0 ? triangles > 0
                              : triangles == 0,
          "mesh active triangle prefix");
  if (test_case == 88)
    require(triangles == 8, "plane cut triangle count");
  double area = 0;
  using Key = std::array<long long, 3>;
  std::map<std::pair<Key, Key>, unsigned> edges;
  for (unsigned i = 0; i < capacity; ++i) {
    float data[24];
    std::memcpy(data, &output[6 * i], sizeof(data));
    if (i >= triangles || error) {
      for (float v : data)
        require(v == 0, "mesh unused/failed output cleared");
      continue;
    }
    avbd::float3 p[3], normal[3];
    Key key[3];
    for (unsigned v = 0; v < 3; ++v) {
      const float *a = data + 8 * v;
      for (unsigned k = 0; k < 8; ++k)
        require(std::isfinite(a[k]), "finite mesh vertex");
      require(a[3] == 1 && a[7] == 0, "mesh vertex ABI");
      p[v] = {a[0], a[1], a[2]};
      normal[v] = {a[4], a[5], a[6]};
      require(std::abs((test_case == 89 ? a[0] + a[1] + a[2] : a[0]) - iso) <
                  2e-6f,
              "vertex on analytic isoplane");
      require(std::abs(avbd::length(normal[v]) - 1) < 2e-5f,
              "unit mesh normal");
      const float c = test_case == 89 ? -1.f / std::sqrt(3.f) : -1.f;
      require(std::abs(a[4] - c) < 2e-5f &&
                  std::abs(a[5] - (test_case == 89 ? c : 0)) < 2e-5f &&
                  std::abs(a[6] - (test_case == 89 ? c : 0)) < 2e-5f,
              "outward analytic normals");
      for (unsigned k = 0; k < 3; ++k) {
        require(a[k] >= -1e-6f && a[k] <= 1 + 1e-6f, "vertex inside grid");
        key[v][k] = std::llround(double(a[k]) * 1e6);
      }
    }
    const auto face = avbd::cross(p[1] - p[0], p[2] - p[0]);
    require(avbd::dot(face, normal[0]) > 0, "nondegenerate outward winding");
    area += .5 * avbd::length(face);
    for (unsigned v = 0; v < 3; ++v) {
      auto a = key[v], b = key[(v + 1) % 3];
      if (b < a)
        std::swap(a, b);
      ++edges[{a, b}];
    }
  }
  require(std::abs(area - expected_area) < 2e-5, "analytic mesh area");
  for (const auto &[edge, count] : edges) {
    require(count <= 2, "nonmanifold mesh edge");
    if (count == 1) {
      bool boundary = false;
      for (unsigned k = 0; k < 3; ++k)
        boundary |= (edge.first[k] == 0 && edge.second[k] == 0) ||
                    (edge.first[k] == 1000000 && edge.second[k] == 1000000);
      require(boundary, "unmatched interior mesh edge");
    }
  }
  std::printf("MPM mesh case=%u triangles=%u area=%g error=%u passed\n",
              test_case, triangles, area, error);
  ++test_case;
#endif
}
