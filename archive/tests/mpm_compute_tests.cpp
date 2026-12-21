// Native GPU transfer reference. Readback is confined to this diagnostic
// executable.
#define SOKOL_IMPL
#include "sokol_app.h"
#include "sokol_gfx.h"
#include "sokol_glue.h"
#include "sokol_log.h"
#undef SOKOL_IMPL
#undef SOKOL_GFX_IMPL
#include "physics_engine/compute/mpm_boundaries.hpp"
#include "physics_engine/compute/mpm_grain_bridge.hpp"
#include "physics_engine/compute/mpm_grain_step.hpp"
#include "physics_engine/compute/mpm_grain_retry.hpp"
#include "physics_engine/compute/mpm_contact_pack.hpp"
#include "physics_engine/compute/mpm_contact_relax.hpp"
#include "physics_engine/compute/mpm_contact_reduce.hpp"
#include "physics_engine/compute/mpm_contact_apply.hpp"
#include "physics_engine/compute/mpm_contact_solve.hpp"
#include "physics_engine/compute/rigid_solve.hpp"
#include "physics_engine/compute/mpm_rigid_step.hpp"
#include "physics_engine/compute/rigid_world.hpp"
#include "physics_engine/compute/mpm_surface_field.hpp"
#include "physics_engine/compute/mpm_surface_mesh.hpp"
#include <map>
#include "scenes/rigid_recipes.hpp"
#include "physics_engine/solvers/rotation.hpp"
#include "physics_engine/compute/mpm_packing.hpp"
#include "physics_engine/compute/mpm_rigid_exchange.hpp"
#include "physics_engine/compute/mpm_transfer.hpp"
#include "physics_engine/coupling/mpm_rigid_contact.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#endif
namespace avbd = fidgets::avbd;
using namespace fidgets::physics;
using namespace fidgets::physics::compute;
namespace {
MpmTransfer transfer;
Storage points, geometry, settings, metadata, impulses, finish_settings,
    world_gate, failed_gate;
unsigned test_case = 0;
#if defined(__EMSCRIPTEN__)
bool pending = false;
#endif
void require(bool ok, const char *why) {
  if (!ok) {
    std::fprintf(stderr, "MPM GPU case %u: %s\n", test_case, why);
    std::exit(1);
  }
}
#if !defined(__EMSCRIPTEN__)
std::vector<Record> read(const Storage &storage) {
  std::vector<Record> out(storage.count());
  auto info = sg_gl_query_buffer_info(storage.buffer());
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  GLint previous = 0;
  glGetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous);
  glBindBuffer(GL_COPY_READ_BUFFER, info.buf[info.active_slot]);
  glGetBufferSubData(GL_COPY_READ_BUFFER, 0, out.size() * sizeof(Record),
                     out.data());
  glBindBuffer(GL_COPY_READ_BUFFER, previous);
  require(glGetError() == GL_NO_ERROR, "readback");
  return out;
}
#endif
void init() {
#if !defined(__EMSCRIPTEN__)
  if (const char *first = std::getenv("FIDGETS_MPM_FIRST_CASE")) {
    char *end=nullptr;const unsigned long value=std::strtoul(first,&end,10);
    require(*first && !*end && value<137,"valid first MPM fixture");
    test_case=unsigned(value);
  }
#endif
  sg_desc d{};
  d.shader_pool_size=512;
  d.pipeline_pool_size=512;
  d.view_pool_size=8192;
  d.buffer_pool_size=4096;
  d.environment = sglue_environment();
  d.logger.func = slog_func;
  sg_setup(&d);
#if defined(__EMSCRIPTEN__)
  EM_ASM({ window.mpmFixtureReady = true; });
#endif
}
// clang-format off
#include "mpm_exchange_fixture.hpp"
#include "mpm_boundary_fixture.hpp"
#include "mpm_energy_fixture.hpp"
#include "mpm_solve_fixture.hpp"
#include "mpm_material_contact_fixture.hpp"
#include "mpm_mechanism_fixture.hpp"
#include "mpm_world_fixture.hpp"
#include "mpm_surface_fixture.hpp"
#include "mpm_mesh_fixture.hpp"
#include "mpm_curved_fixture.hpp"
#include "mpm_press_fixture.hpp"
#include "mpm_grain_bridge_fixture.hpp"
#include "mpm_grain_step_fixture.hpp"
// clang-format on
void frame() {
#if defined(__EMSCRIPTEN__)
  if (!pending)
    return;
  pending = false;
#endif
  if(test_case>=117){run_mpm_grain_step();return;}
  if(test_case>=108){run_grain_bridge();return;}
  if(test_case>=106){run_mpm_press();return;}
  if(test_case>=104){run_kinematic_retry();return;}
  if(test_case>=101){run_mpm_press();return;}
  if(test_case>=98){run_contact_solve();return;}
  if(test_case>=95){run_curved_surface();return;}
  if(test_case>=88){run_surface_mesh();return;}
  if(test_case>=82){run_surface_field();return;}
  if(test_case>=77){run_mpm_world();return;}
  if(test_case>=74){run_mpm_mechanism();return;}
  if(test_case>=61){run_material_contact();return;}
  if(test_case>=56){run_contact_solve();return;}
  if(test_case>=49){run_energy();return;}
  if (test_case >= 37) {
    run_boundary();
    return;
  }
  if (test_case >= 27) {
    run_exchange();
    return;
  }
  const unsigned count =
                     test_case == 0 ? 0
                     : (test_case == 2 || test_case == 19 || test_case == 26)
                         ? 129
                         : 2,
                 capacity = std::max(1u, count);
  std::vector<MpmPoint> input;
  for (unsigned i = 0; i < count; ++i) {
    MpmPoint p;
    p.position = {1.31f + .01f * float(i % 5), 1.43f, 1.55f};
    p.mass = 2 + float(i % 3);
    p.rest_volume = .01f * p.mass;
    p.velocity = {.2f, -.1f, .3f};
    p.affine = {.01f, .02f, .03f, -.04f, .05f, .06f, .07f, -.08f, .09f};
    p.strain = avbd::diagonal(1.1f, .95f, 1.03f);
    p.volume_ratio = 1.02f;
    if (test_case == 12)
      p.strain = {1.1f, .02f, .03f, .02f, 1.2f, .04f, .03f, .04f, 1.3f};
    if (test_case == 17) {
      p.position.x = 2.89f;
      p.velocity = {30, 0, 0};
    }
    if (test_case == 18 || ((test_case == 20 || test_case == 23) && i == 1))
      p.velocity = {100, 0, 0};
    if (test_case >= 25) {
      p.velocity = {.1f, .02f, -.01f};
      p.affine = {};
      p.strain = avbd::diagonal(1, 1, 1);
      p.volume_ratio = 1;
      p.material = {0, 0, 0};
    }
    input.push_back(p);
  }
  auto packed = pack_mpm({}, input);
  packed.points.resize(9 * capacity);
  MpmDomain reference({}, input);
  reference.particle_to_grid(.001f);
  Record step{};
  float dt = test_case == 4 ? 1.f : .001f;
  std::memcpy(&step.x, &dt, 4);
  const float acceleration[3]{test_case >= 25 ? 0.f : .25f,
                              test_case >= 25 ? 0.f : -.5f,
                              test_case >= 25 ? 0.f : -4.f};
  const unsigned intervals = test_case == 25 ? 1000 : test_case == 26 ? 128 : 1;
  std::memcpy(&step.y, acceleration, 12);
  Record meta{count, 0, test_case == 6 ? 8u : 0u, 1234};
  unsigned expected_error =
      test_case == 3 ? (invalid_mpm_state | mpm_step_exceeded)
      : test_case == 5 || (test_case >= 7 && test_case <= 9) || test_case == 11
          ? invalid_mpm_state
      : test_case == 4  ? mpm_step_exceeded
      : test_case == 6  ? 8u
      : test_case == 10 ? capacity_exceeded
                        : 0u;
  if (test_case == 14 || test_case == 15 || test_case == 16 || test_case == 17)
    expected_error = invalid_mpm_state;
  if (test_case == 18 || test_case == 20 || test_case == 23)
    expected_error = mpm_step_exceeded;
  if (test_case == 3)
    packed.points[0].w = 0;
  if (test_case == 5)
    packed.points[0].x = 0;
  if (test_case == 7)
    packed.points[5].y = 0x3e800000u;
  if (test_case == 8)
    packed.points[5].x = 0xbf800000u;
  if (test_case == 9)
    packed.points[1].x = 0x7fc00000u;
  if (test_case == 10)
    meta.x = count + 1;
  if (test_case == 11)
    packed.grid[1].x = 129;
  std::vector<Record> kicks(4096);
  unsigned loaded = 0;
  for (unsigned i = 1; i < 4096; ++i)
    if (reference.grid()[i].mass > reference.grid()[loaded].mass)
      loaded = i;
  if (test_case == 13) {
    const float kick[4]{.001f, -.002f, .003f, 0};
    std::memcpy(&kicks[loaded], kick, 16);
  }
  if (test_case == 14)
    kicks[0].x = 0x3f800000u;
  if (test_case == 15)
    kicks[loaded].x = 0x7fc00000u;
  reference.update_grid({acceleration[0], acceleration[1], acceleration[2]});
  if (test_case == 13)
    reference.apply_grid_impulse(loaded, {.001f, -.002f, .003f});
  std::vector<float> expected_velocity;
  for (const auto &node : reference.grid())
    expected_velocity.insert(
        expected_velocity.end(),
        {node.velocity.x, node.velocity.y, node.velocity.z, node.mass});
  PackedMpm expected_proposal = packed;
  if (!expected_error) {
    reference.grid_to_particle(test_case >= 25 ? 0.f : 2.f);
    reference.commit();
    for (unsigned n = 1; n < intervals; ++n)
      reference.step(.001f, {}, 0);
    expected_proposal = pack_mpm({}, reference.points());
    expected_proposal.points.resize(9 * capacity);
  }
  Record finish{};
  float damping = test_case == 16 ? -1.f : test_case >= 25 ? 0.f : 2.f;
  std::memcpy(&finish.x, &damping, 4);
  require(finish_settings.setup(1, "physics-state-mpm-fixture-finish", &finish),
          "finish settings");
  Record gate{41, 19, (test_case == 21 || test_case == 23) ? 8u : 0u, 1234},
      bad_gate{0, 0, 8, 1234};
  require(world_gate.setup(1, "physics-state-mpm-fixture-world-gate", &gate) &&
              failed_gate.setup(1, "physics-state-mpm-fixture-failed-gate",
                                &bad_gate),
          "world gates");
  require(transfer.setup({capacity, 4096}), "setup");
  require(
      impulses.setup(4096, "physics-state-mpm-fixture-impulses", kicks.data()),
      "impulse input");
  require(points.setup(9 * capacity, "physics-state-mpm-fixture-points",
                       packed.points.data()) &&
              geometry.setup(2, "physics-state-mpm-fixture-geometry",
                             packed.grid.data()) &&
              settings.setup(1, "physics-state-mpm-fixture-settings", &step) &&
              metadata.setup(1, "physics-state-mpm-fixture-input", &meta),
          "inputs");
#if defined(__EMSCRIPTEN__)
  std::vector<float> expected;
  for (const auto &node : reference.grid()) {
    expected.insert(expected.end(), {node.momentum.x, node.momentum.y,
                                     node.momentum.z, node.mass});
  }
  EM_ASM(
      {
        window.mpmExpected = ({
          grid : Array.from(HEAPF32.subarray($0 >>> 2, ($0 >>> 2) + $1)),
          particles : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $3)),
          error : $4,
          count : $5,
          velocity : Array.from(HEAPF32.subarray($6 >>> 2, ($6 >>> 2) + $7)),
          proposal : Array.from(HEAPU32.subarray($8 >>> 2, ($8 >>> 2) + $3)),
          committed : $9,
          worldError : $10,
          intervals : $11
        });
        window.__mpmAudit.begin();
      },
      expected.data(), expected.size(), packed.points.data(),
      packed.points.size() * 4, expected_error, count, expected_velocity.data(),
      expected_velocity.size(), expected_proposal.points.data(),
      test_case == 19 || test_case == 22 || test_case == 24 || test_case >= 25,
      test_case == 23 ? (expected_error | gate.z) : gate.z, intervals);
#endif
  // Reuse every workspace immediately: the second proposal must not double mass
  // or retain a prior error/segment count. No intervening host observation.
  transfer.scatter(points, geometry, settings, metadata);
  transfer.scatter(points, geometry, settings, metadata);
  transfer.update_grid(settings, impulses);
  transfer.update_grid(settings, impulses);
  transfer.reconstruct(points, geometry, settings, finish_settings);
  if (test_case >= 23) {
    transfer.merge_errors(world_gate);
    transfer.merge_errors(world_gate);
  }
  if (test_case >= 19) {
    transfer.commit(points, test_case == 22 ? failed_gate : world_gate);
    bool duplicate = false;
    try {
      transfer.commit(points, world_gate);
    } catch (const std::invalid_argument &) {
      duplicate = true;
    }
    require(duplicate, "duplicate commit rejected");
  }
  if (test_case == 22) {
    transfer.scatter(points, geometry, settings, metadata);
    transfer.update_grid(settings, impulses);
    transfer.reconstruct(points, geometry, settings, finish_settings);
    transfer.commit(points, world_gate);
  }
  for (unsigned n = 1; n < intervals; ++n) {
    transfer.scatter(points, geometry, settings, metadata);
    transfer.update_grid(settings, impulses);
    transfer.reconstruct(points, geometry, settings, finish_settings);
    transfer.merge_errors(world_gate);
    transfer.commit(points, world_gate);
  }
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = {testCase : $0};
      },
      test_case);
#else
  const auto result = read(transfer.grid()), status = read(transfer.metadata());
  require(status[0].z == expected_error, "error gate");
  require(read(world_gate)[0].z ==
              (test_case == 23 ? (expected_error | gate.z) : gate.z),
          "common error propagation");
  const auto common = read(world_gate)[0];
  require(common.x == 41 && common.y == 19 && common.w == 1234,
          "common gate metadata preserved");
  const auto after = read(points);
  if (test_case == 19 || test_case == 22 || test_case == 24 ||
      test_case >= 25) {
    const auto proposed = read(transfer.proposed());
    require(std::memcmp(after.data(), proposed.data(),
                        after.size() * sizeof(Record)) == 0,
            "commit did not publish exact proposal");
  } else
    require(std::memcmp(after.data(), packed.points.data(),
                        after.size() * sizeof(Record)) == 0,
            "rejected/uncommitted particles changed");
  if (!expected_error && intervals > 1) {
    double mass = 0;
    avbd::float3 momentum{};
    for (unsigned i = 0; i < count; ++i) {
      float p[4], v[4], material[4];
      std::memcpy(p, &after[9 * i], 16);
      std::memcpy(v, &after[9 * i + 1], 16);
      std::memcpy(material, &after[9 * i + 8], 16);
      require(after[9 * i].w == packed.points[9 * i].w &&
                  after[9 * i + 1].w == packed.points[9 * i + 1].w,
              "sustained explicit mass/volume");
      for (unsigned k = 0; k < 3; ++k)
        require(std::isfinite(p[k]) &&
                    std::abs(p[k] - (input[i].position[k] +
                                     input[i].velocity[k] *
                                         (.001f * intervals))) < .001f &&
                    std::abs(v[k] - input[i].velocity[k]) < .001f,
                "sustained translation envelope");
      require(material[0] > .95f && material[0] < 1.05f,
              "sustained volume envelope");
      mass += p[3];
      momentum += avbd::float3{v[0], v[1], v[2]} * p[3];
    }
    require(avbd::length(momentum - avbd::float3{.1f, .02f, -.01f} *
                                        float(mass)) < .001f * (1 + mass),
            "sustained momentum");
  }
  if (!expected_error && intervals == 1) {
    const auto proposal = read(transfer.proposed());
    for (unsigned i = 0; i < proposal.size(); ++i) {
      float a[4], b[4];
      std::memcpy(a, &proposal[i], 16);
      std::memcpy(b, &expected_proposal.points[i], 16);
      for (unsigned k = 0; k < 4; ++k)
        require(std::isfinite(a[k]) &&
                    std::abs(a[k] - b[k]) < 2e-5f + 2e-5f * std::abs(b[k]),
                "CPU particle reconstruction");
    }

    const auto updated = read(transfer.velocities());
    for (unsigned i = 0; i < updated.size(); ++i) {
      float v[4];
      std::memcpy(v, &updated[i], 16);
      for (unsigned k = 0; k < 4; ++k)
        require(std::isfinite(v[k]) &&
                    std::abs(v[k] - expected_velocity[4 * i + k]) <
                        2e-5f + 2e-5f * std::abs(expected_velocity[4 * i + k]),
                "CPU grid velocity/impulse");
    }

    double mass = 0;
    avbd::float3 momentum{};
    for (unsigned i = 0; i < result.size(); ++i) {
      float v[4];
      std::memcpy(v, &result[i], 16);
      const auto &r = reference.grid()[i];
      const float expected[]{r.momentum.x, r.momentum.y, r.momentum.z, r.mass};
      for (unsigned k = 0; k < 4; ++k)
        require(std::isfinite(v[k]) &&
                    std::abs(v[k] - expected[k]) <
                        2e-5f + 2e-5f * std::abs(expected[k]),
                "CPU grid contribution");
      mass += v[3];
      momentum += avbd::float3{v[0], v[1], v[2]};
    }
    double initial_mass = 0;
    avbd::float3 initial_momentum{};
    for (const auto &p : input) {
      initial_mass += p.mass;
      initial_momentum += p.velocity * p.mass;
    }
    require(std::abs(mass - initial_mass) < 1e-4 * (1 + initial_mass) &&
                avbd::length(momentum - initial_momentum) <
                    1e-4 * (1 + initial_mass),
            "mass/momentum balance");
  }
  std::printf("MPM GPU case=%u particles=%u error=%u bytes=%llu passed\n",
              test_case, count, status[0].z,
              (unsigned long long)transfer.resident_bytes());
  ++test_case;
#endif
}
void cleanup() {
  mgs_retry.shutdown();
  mgs_root.shutdown(); mgs_partial.shutdown(); mgs_failure.shutdown();
  combined_grain_step.shutdown();
  mgs_late_velocity.shutdown();
  for(auto *s:{&mgs_points,&mgs_geometry,&mgs_settings,&mgs_finish,&mgs_material_meta,&mgs_gate,&mgs_spheres,&mgs_motion,&mgs_rotation,&mgs_materials,&mgs_ids,&mgs_filters,&mgs_grain_settings,&mgs_grain_meta})s->shutdown();
  grain_bridge.shutdown();
  for(auto *s:{&bridge_spheres,&bridge_motion,&bridge_rotation,&bridge_material,&bridge_ids,&bridge_filters,&bridge_geometry,&bridge_meta,&bridge_nodes,&bridge_grid_meta,&bridge_gate,&bridge_bad_velocity})s->shutdown();
  press_saved_history.shutdown();
  surface_mesh.shutdown();mesh_field.shutdown();mesh_field_metadata.shutdown();mesh_geometry.shutdown();
  surface_field.shutdown();surface_points.shutdown();surface_material.shutdown();surface_empty.shutdown();
  mpm_scene_world.shutdown();
  material_step.shutdown();
  material_rigid.shutdown();
  for(auto *s:{&material_edges,&material_definitions,&material_joint_meta,&material_cache,&material_contact_meta,&material_integration_settings,&material_primal_settings,&material_joint_settings,&material_contact_settings})s->shutdown();
  contact_solve.shutdown();
  energy_linear.shutdown();
  energy_angular.shutdown();
  boundary_commit_gate.shutdown();
  boundary_apply.shutdown();
  boundary_reduce.shutdown();
  boundary_relax.shutdown();
  boundary_pack.shutdown();
  boundary_velocities.shutdown();
  boundary_properties.shutdown();
  boundary_materials.shutdown();
  boundary_stage.shutdown();
  boundary_nodes.shutdown();
  boundary_geometry.shutdown();
  boundary_poses.shutdown();
  boundary_shapes.shutdown();
  boundary_filters.shutdown();
  boundary_body_meta.shutdown();
  boundary_material_meta.shutdown();
  exchange_stage.shutdown();
  exchange_input.shutdown();
  exchange_metadata.shutdown();
  transfer.shutdown();
  points.shutdown();
  geometry.shutdown();
  settings.shutdown();
  metadata.shutdown();
  impulses.shutdown();
  finish_settings.shutdown();
  world_gate.shutdown();
  failed_gate.shutdown();
  sg_shutdown();
}
} // namespace
sapp_desc sokol_main(int, char **) {
  sapp_desc d{};
  d.init_cb = init;
  d.frame_cb = frame;
  d.cleanup_cb = cleanup;
  d.width = 400;
  d.height = 200;
  d.window_title = "Fidgets MPM GPU transfer tests";
  d.logger.func = slog_func;
  return d;
}

#if defined(__EMSCRIPTEN__)
extern "C" EMSCRIPTEN_KEEPALIVE void mpm_fixture_run(unsigned c) {
  require(c < 137, "fixture index");
  test_case = c;
  pending = true;
  EM_ASM({ window.mpmFixtureResult = null; });
}
#endif
