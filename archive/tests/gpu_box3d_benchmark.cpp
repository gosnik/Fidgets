// Native Linux-only benchmark.  GPU state remains resident through timed work;
// GL readback is a post-run acceptance check.
#define SOKOL_IMPL
#include "sokol_app.h"
#include "sokol_gfx.h"
#include "sokol_glue.h"
#include "sokol_log.h"
#undef SOKOL_IMPL
#undef SOKOL_GFX_IMPL
#include "box3d_world.hpp"
#include "physics_engine/compute/rigid_world.hpp"
#include "physics_engine/diagnostics/gpu_trace.hpp"
#include "rigid_benchmark_fixture.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
using namespace fidgets::physics;
using namespace fidgets::physics::compute;
namespace {
using fidgets::tests::rigid_benchmark::Workload;
int steps = 600, repeats = 3, warmup = 120, pairs = 1024, contacts = 2048,
    colors = 16, rounds = 64, retry_halvings = 0;
std::string filter, report_file, trajectory_file;
bool allow_software = false;
int fused_limit = 512, iterations_per_dispatch = 1;
bool verify_trajectory = false, pointer_enabled = false, sweep_iterations = false;
bool reuse_iteration_pack = true, resident_iterations = true, spread_contacts = true;
// Tolerances for candidates whose arithmetic order differs from the reference.
double tolerance_position = 1e-3, tolerance_angle = 1e-3, tolerance_velocity = 1e-2;
// Rounding-noise baseline: the candidate is the canonical solver with the last
// dynamic body's initial x position moved by one float ulp at unit scale.
bool perturb_baseline = false;
bool parallel_islands = false, parallel_constraints = false, partition_contacts = true;
bool cache_topology = true, cached_derivatives = false, compact_active = false,
     gpu_sleep = false, indirect = true, refit = false;
bool benchmark_failed = false;
bool gpu_kernel_profile = false;
bool profile_color_dual = false;
int interleave_block = 0;
std::ostringstream output;
fidgets::physics::GpuTrace gpu_trace;
struct Samples {
  std::vector<double> submit, complete, wait, gpu, batch;
  std::vector<double> active_bodies;
  double awake = 0;
  std::uint64_t accepted = 0, resident_bytes = 0;
  std::uint32_t sticky_error = 0;
  std::uint64_t dispatches = 0;
};
struct TimerQuery {
  GLuint id = 0;
  TimerQuery() {
    glGenQueries(1, &id);
    if (!id || glGetError() != GL_NO_ERROR)
      throw std::runtime_error("GL timer query creation failed");
  }
  ~TimerQuery() {
    if (id)
      glDeleteQueries(1, &id);
  }
};
struct Fence {
  GLsync value = nullptr;
  ~Fence() {
    if (value)
      glDeleteSync(value);
  }
};
std::string q(const std::string &s);
// This is deliberately a second, opt-in trace run.  Timestamp commands are
// inserted by the dispatch hook (before a direct dispatch, after an indirect
// dispatch). Normal benchmark and validation windows never pay for them.
class KernelProfile {
public:
  struct Entry { std::uint64_t ns = 0, dispatches = 0; };
  void install() {
    sg_trace_hooks hooks{};
    hooks.user_data = this;
    hooks.make_pipeline = [](const sg_pipeline_desc *d, sg_pipeline p, void *u) {
      auto &self = *static_cast<KernelProfile *>(u);
      self.named(p, d);
      if (self.previous_.make_pipeline) self.previous_.make_pipeline(d, p, self.previous_.user_data);
    };
    hooks.init_pipeline = [](sg_pipeline p, const sg_pipeline_desc *d, void *u) {
      auto &self = *static_cast<KernelProfile *>(u);
      self.named(p, d);
      if (self.previous_.init_pipeline) self.previous_.init_pipeline(p, d, self.previous_.user_data);
    };
    hooks.destroy_pipeline = [](sg_pipeline p, void *u) {
      auto &self = *static_cast<KernelProfile *>(u);
      if (self.previous_.destroy_pipeline) self.previous_.destroy_pipeline(p, self.previous_.user_data);
    };
    hooks.uninit_pipeline = [](sg_pipeline p, void *u) {
      auto &self = *static_cast<KernelProfile *>(u);
      if (self.previous_.uninit_pipeline) self.previous_.uninit_pipeline(p, self.previous_.user_data);
    };
    hooks.apply_pipeline = [](sg_pipeline p, void *u) {
      auto &self = *static_cast<KernelProfile *>(u);
      self.current_ = p.id;
      if (self.previous_.apply_pipeline) self.previous_.apply_pipeline(p, self.previous_.user_data);
    };
    hooks.dispatch = [](int x, int y, int z, void *u) {
      auto &self = *static_cast<KernelProfile *>(u);
      self.mark_dispatch();
      if (self.previous_.dispatch) self.previous_.dispatch(x, y, z, self.previous_.user_data);
    };
    previous_ = sg_install_trace_hooks(&hooks);
  }
  void uninstall() { sg_install_trace_hooks(&previous_); }
  void begin(int steps) {
    totals_.clear(); queries_.clear(); current_ = 0; active_ = true;
    steps_ = steps;
    GLuint first = 0; glGenQueries(1, &first);
    if (!first) throw std::runtime_error("GL timestamp query creation failed");
    glQueryCounter(first, GL_TIMESTAMP); queries_.push_back({first, 0});
  }
  void end() {
    active_ = false;
    glFinish();
    for (size_t i = 1; i < queries_.size(); ++i) {
      GLuint64 before = 0, after = 0;
      glGetQueryObjectui64v(queries_[i - 1].id, GL_QUERY_RESULT, &before);
      glGetQueryObjectui64v(queries_[i].id, GL_QUERY_RESULT, &after);
      totals_[queries_[i].pipeline].ns += after - before;
      ++totals_[queries_[i].pipeline].dispatches;
    }
    for (const auto &q : queries_) glDeleteQueries(1, &q.id);
    queries_.clear();
    if (glGetError() != GL_NO_ERROR) throw std::runtime_error("GL timestamp query result failed");
  }
  void emit() const {
    std::unordered_map<std::string, Entry> by_label;
    for (const auto &[id, value] : totals_) {
      auto &total = by_label[name(id)];
      total.ns += value.ns;
      total.dispatches += value.dispatches;
    }
    std::vector<std::pair<std::string, Entry>> ranked;
    for (const auto &[label, value] : by_label) ranked.push_back({label, value});
    std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.second.ns > b.second.ns; });
    output << ",\"gpu_kernel_profile\":{\"steps\":" << steps_ << ",\"method\":\"GL_TIMESTAMP intervals ending at labeled dispatch hooks (before direct dispatch, after indirect dispatch)\",\"kernels\":[";
    for (size_t i = 0; i < ranked.size(); ++i) {
      if (i) output << ',';
      output << "{\"label\":" << q(ranked[i].first) << ",\"gpu_ms\":" << ranked[i].second.ns / 1e6
             << ",\"dispatches\":" << ranked[i].second.dispatches << '}';
    }
    output << "]}";
  }
private:
  struct Query { GLuint id; std::uint32_t pipeline; };
  void named(sg_pipeline p, const sg_pipeline_desc *d) { names_[p.id] = d && d->label ? d->label : "unnamed"; }
  std::string name(std::uint32_t id) const { auto i = names_.find(id); return i == names_.end() ? "unnamed" : i->second; }
  void mark_dispatch() {
    if (!active_) return;
    GLuint query = 0; glGenQueries(1, &query);
    if (!query) throw std::runtime_error("GL timestamp query creation failed");
    glQueryCounter(query, GL_TIMESTAMP); queries_.push_back({query, current_});
  }
  sg_trace_hooks previous_{};
  std::unordered_map<std::uint32_t, std::string> names_;
  std::unordered_map<std::uint32_t, Entry> totals_;
  std::vector<Query> queries_;
  std::uint32_t current_ = 0;
  int steps_ = 0;
  bool active_ = false;
};
KernelProfile kernel_profile;
// Queue-preserving timestamp split for the color -> first-dual handoff. Trace
// callbacks precede their Sokol call; these markers therefore expose the
// command boundaries without adding a barrier or CPU/GPU synchronization.
// This profile owns the trace hooks for a separate world, from setup to
// shutdown, outside the throughput and resource-accounting samples.
class ColorDualProfile {
public:
  void install() {
    sg_trace_hooks hooks{};
    hooks.user_data = this;
    hooks.make_pipeline = [](const sg_pipeline_desc *d, sg_pipeline p, void *u) {
      auto &self = *static_cast<ColorDualProfile *>(u);
      self.names_[p.id] = d && d->label ? d->label : "unnamed";
      if (self.previous_.make_pipeline) self.previous_.make_pipeline(d, p, self.previous_.user_data);
    };
    hooks.init_pipeline = [](sg_pipeline p, const sg_pipeline_desc *d, void *u) {
      auto &self = *static_cast<ColorDualProfile *>(u);
      self.names_[p.id] = d && d->label ? d->label : "unnamed";
      if (self.previous_.init_pipeline) self.previous_.init_pipeline(p, d, self.previous_.user_data);
    };
    hooks.apply_pipeline = [](sg_pipeline p, void *u) {
      auto &self = *static_cast<ColorDualProfile *>(u);
      self.pipeline(p);
      if (self.previous_.apply_pipeline) self.previous_.apply_pipeline(p, self.previous_.user_data);
    };
    hooks.apply_bindings = [](const sg_bindings *b, void *u) {
      auto &self = *static_cast<ColorDualProfile *>(u);
      self.bindings();
      if (self.previous_.apply_bindings) self.previous_.apply_bindings(b, self.previous_.user_data);
    };
    hooks.dispatch = [](int x, int y, int z, void *u) {
      auto &self = *static_cast<ColorDualProfile *>(u);
      self.dispatch(x >= 0);
      if (self.previous_.dispatch) self.previous_.dispatch(x, y, z, self.previous_.user_data);
    };
    previous_ = sg_install_trace_hooks(&hooks);
  }
  void uninstall() { sg_install_trace_hooks(&previous_); }
  void begin(int steps) {
    totals_[0] = totals_[1] = totals_[2] = totals_[3] = 0;
    // A previous failed profile can leave completed query sets unread.
    discard_intervals();
    discard_markers();
    current_ = 0; state_ = Idle; active_ = true; steps_ = steps;
  }
  void end() {
    active_ = false;
    glFinish();
    for (auto &interval : intervals_) {
      GLuint64 stamp[5]{};
      for (int i = 0; i < 5; ++i) {
        glGetQueryObjectui64v(interval[i], GL_QUERY_RESULT, &stamp[i]);
        glDeleteQueries(1, &interval[i]);
        interval[i] = 0;
      }
      for (int i = 0; i < 4; ++i) totals_[i] += stamp[i + 1] - stamp[i];
    }
    // The final dual dispatch has no following apply_pipeline marker. Do not
    // leak its four outstanding timestamp queries or count a partial interval.
    discard_markers();
    if (glGetError() != GL_NO_ERROR) throw std::runtime_error("color/dual profile query result failed");
    if (intervals_.empty())
      throw std::runtime_error("color/dual profile observed no adjacent width-1 contact-tile color/dual dispatch pair");
  }
  void emit() const {
    output << ",\"gpu_color_dual_profile\":{\"steps\":" << steps_
           << ",\"method\":\"GL_TIMESTAMP markers in ordinary queue: pre-color dispatch, dual apply_pipeline, dual apply_bindings, pre-dual dispatch, next apply_pipeline\""
           << ",\"intervals\":" << intervals_.size()
           << ",\"adjacent_gpu_ms\":{\"pre_color_to_dual_apply\":" << totals_[0] / 1e6
           << ",\"dual_apply_to_bindings\":" << totals_[1] / 1e6
           << ",\"bindings_to_pre_dual_dispatch\":" << totals_[2] / 1e6
           << ",\"pre_dual_dispatch_to_next_pipeline\":" << totals_[3] / 1e6 << "}"
           << ",\"per_step_adjacent_gpu_ms\":{\"pre_color_to_dual_apply\":" << totals_[0] / (1e6 * steps_)
           << ",\"dual_apply_to_bindings\":" << totals_[1] / (1e6 * steps_)
           << ",\"bindings_to_pre_dual_dispatch\":" << totals_[2] / (1e6 * steps_)
           << ",\"pre_dual_dispatch_to_next_pipeline\":" << totals_[3] / (1e6 * steps_) << "}"
           << ",\"caveat\":\"Timestamps preserve ordinary queueing and include intervening GL command/state cost; they are not isolated kernel durations.\"}";
  }
private:
  void discard_markers() {
    for (int i = 0; i < marker_count_; ++i) {
      if (markers_[i]) glDeleteQueries(1, &markers_[i]);
      markers_[i] = 0;
    }
    marker_count_ = 0;
  }
  void discard_intervals() {
    for (auto &interval : intervals_)
      for (auto &query : interval)
        if (query) glDeleteQueries(1, &query);
    intervals_.clear();
  }
  bool color() const { return label() == "rigid_color_solve_tiles_shader"; }
  bool dual() const { return label() == "contacts_dual_tiles_shader"; }
  void timestamp() {
    if (marker_count_ == int(markers_.size()))
      throw std::runtime_error("color/dual profile marker overflow");
    GLuint id = 0; glGenQueries(1, &id);
    if (!id) throw std::runtime_error("GL timestamp query creation failed");
    glQueryCounter(id, GL_TIMESTAMP); markers_[marker_count_++] = id;
  }
  void pipeline(sg_pipeline p) {
    if (active_ && state_ == AfterDualDispatch) {
      timestamp();
      intervals_.push_back(markers_);
      marker_count_ = 0; state_ = Idle;
    }
    current_ = p.id;
    if (!active_ || state_ == Idle) return;
    if (state_ == AfterColor && dual()) { timestamp(); state_ = AtDualApply; }
    else { discard_markers(); state_ = Idle; }
  }
  void bindings() { if (active_ && state_ == AtDualApply && dual()) { timestamp(); state_ = AtBindings; } }
  void dispatch(bool direct) {
    if (!active_) return;
    if (!direct) { discard_markers(); state_ = Idle; return; }
    if (color()) { discard_markers(); timestamp(); state_ = AfterColor; }
    else if (dual() && state_ == AtBindings) { timestamp(); state_ = AfterDualDispatch; }
  }
  std::string label() const {
    const auto i = names_.find(current_);
    return i == names_.end() ? "" : i->second;
  }
  sg_trace_hooks previous_{};
  std::unordered_map<std::uint32_t, std::string> names_;
  enum State { Idle, AfterColor, AtDualApply, AtBindings, AfterDualDispatch };
  std::array<std::uint64_t, 4> totals_{};
  std::array<GLuint, 5> markers_{};
  std::vector<std::array<GLuint, 5>> intervals_;
  std::uint32_t current_ = 0;
  int marker_count_ = 0, steps_ = 0;
  State state_ = Idle;
  bool active_ = false;
};
ColorDualProfile color_dual_profile;
double pct(std::vector<double> x, double p) {
  std::sort(x.begin(), x.end());
  return x[x.size() ? std::min(x.size() - 1, size_t(p * x.size())) : 0];
}
std::string q(const std::string &s) {
  std::string r = "\"";
  for (unsigned char c : s) {
    switch (c) {
    case '\"':
      r += "\\\"";
      break;
    case '\\':
      r += "\\\\";
      break;
    case '\n':
      r += "\\n";
      break;
    case '\r':
      r += "\\r";
      break;
    case '\t':
      r += "\\t";
      break;
    default:
      if (c < 0x20)
        r += ' ';
      else
        r += char(c);
    }
  }
  return r + '\"';
}
std::vector<Record> read(const Storage &s, unsigned count) {
  if (count > s.count()) throw std::runtime_error("readback exceeds storage size");
  std::vector<Record> v(count);
  auto i = sg_gl_query_buffer_info(s.buffer());
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  GLint previous = 0;
  glGetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous);
  glBindBuffer(GL_COPY_READ_BUFFER, i.buf[i.active_slot]);
  glGetBufferSubData(GL_COPY_READ_BUFFER, 0, v.size() * sizeof(Record),
                     v.data());
  glBindBuffer(GL_COPY_READ_BUFFER, previous);
  if (glGetError() != GL_NO_ERROR)
    throw std::runtime_error("GL benchmark readback failed");
  return v;
}
std::vector<Record> read(const Storage &s) { return read(s, s.count()); }
bool valid(RigidWorld &w, float floor) {
  auto c = read(w.clock())[0];
  if (c.z)
    return false;
  auto poses = read(w.poses()), velocities = read(w.velocities());
  for (std::uint32_t i = 0; i < w.body_capacity(); ++i) {
    auto r = poses[i];
    float x, y, z;
    std::memcpy(&x, &r.x, 4);
    std::memcpy(&y, &r.y, 4);
    std::memcpy(&z, &r.z, 4);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        z < floor)
      return false;
    float vx, vy, vz, wx, wy, wz, qx, qy, qz, qw;
    std::memcpy(&vx, &velocities[i].x, 4);
    std::memcpy(&vy, &velocities[i].y, 4);
    std::memcpy(&vz, &velocities[i].z, 4);
    const auto angular = velocities[w.body_capacity() + i];
    std::memcpy(&wx, &angular.x, 4);
    std::memcpy(&wy, &angular.y, 4);
    std::memcpy(&wz, &angular.z, 4);
    const auto q = poses[w.body_capacity() + i];
    std::memcpy(&qx, &q.x, 4);
    std::memcpy(&qy, &q.y, 4);
    std::memcpy(&qz, &q.z, 4);
    std::memcpy(&qw, &q.w, 4);
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) ||
        !std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz) ||
        !std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz) ||
        !std::isfinite(qw))
      return false;
  }
  return true;
}
RigidWorldCapacity capacities(int width) {
  RigidWorldCapacity c;
  c.pairs = pairs;
  c.contacts = contacts;
  c.colors = colors;
  c.coloring_rounds = rounds;
  c.batch_compute = true;
  c.fused_body_limit = fused_limit;
  c.pointer = pointer_enabled;
  c.partition_contacts = partition_contacts;
  c.iterations_per_dispatch = width;
  c.reuse_iteration_pack = reuse_iteration_pack;
  c.parallel_islands = parallel_islands; c.parallel_constraints = parallel_constraints;
  c.cache_topology = cache_topology;
  c.cache_step_derivatives = cached_derivatives;
  c.compact_active = compact_active;
  c.gpu_sleeping = gpu_sleep;
  c.indirect_dispatch = indirect;
  c.refit_broadphase = refit;
  c.resident_iterations = resident_iterations;
  c.spread_contacts = spread_contacts;
  return c;
}
// Largest committed-state differences between reference and candidate.
struct Deviation {
  double position = 0, angle = 0, linear = 0, angular = 0;
  int position_step = 0, contact_count_steps = 0;
  bool exact = true;
};
float f32(std::uint32_t bits) { float v; std::memcpy(&v, &bits, 4); return v; }
// Compare committed state after every step in fresh worlds, outside timing.
// Contact capacity includes unused records whose contents are unspecified.
// Reordered arithmetic (spread contacts) cannot match bit for bit; it must
// accept exactly the same steps and stay within the state tolerances.
Deviation verify_pair(const Workload &w, int width, bool force_rejection) {
  Deviation deviation;
  auto scene = w.scene;
  scene.world.max_step_halvings = retry_halvings;
  auto candidate_capacity = capacities(width);
  if (force_rejection) candidate_capacity.contacts = 1;
  auto reference_capacity = candidate_capacity;
  reference_capacity.iterations_per_dispatch = 1;
  reference_capacity.resident_iterations = false;
  reference_capacity.spread_contacts = false;
  const bool tolerant = !force_rejection && (perturb_baseline || (candidate_capacity.resident_iterations &&
                                             candidate_capacity.spread_contacts && w.scene.constraints.empty()));
  deviation.exact = !tolerant;
  auto candidate_scene = scene;
  if (perturb_baseline && !force_rejection) {
    candidate_capacity = reference_capacity;
    for (auto it = candidate_scene.bodies.rbegin(); it != candidate_scene.bodies.rend(); ++it)
      if (it->description.motion == Motion::dynamic) {
        // One ulp at unit scale, so a zero coordinate is not nudged into a denormal.
        const float x = it->description.position.x;
        it->description.position.x = x + std::ldexp(1.0f, -23) * std::max(std::abs(x), 1.0f);
        break;
      }
  }
  RigidWorld reference, candidate;
  if (!reference.setup(scene, reference_capacity) || !candidate.setup(candidate_scene, candidate_capacity))
    throw std::runtime_error("trajectory comparison setup failed");
  const auto equal = [&](const Storage &a, const Storage &b, unsigned records,
                         const char *field, int step) {
    const auto left = read(a, records), right = read(b, records);
    if (std::memcmp(left.data(), right.data(), records * sizeof(Record)) != 0)
      throw std::runtime_error(std::string(field) + " differs at step " + std::to_string(step));
  };
  const int length = force_rejection ? 2 : warmup + steps;
  const auto original_poses = read(reference.poses());
  for (int step = 1; step <= length; ++step) {
    reference.step();
    candidate.step();
    equal(reference.clock(), candidate.clock(), 1, "acceptance clock", step);
    const auto clock = read(candidate.clock())[0];
    if (force_rejection ? (!clock.z || clock.x || clock.w) :
                          (clock.z || clock.x != static_cast<unsigned>(step) || !clock.w))
      throw std::runtime_error("unexpected acceptance at step " + std::to_string(step));
    if (tolerant) {
      const unsigned n = candidate.body_capacity();
      const auto rp = read(reference.poses()), cp = read(candidate.poses());
      const auto rv = read(reference.velocities()), cv = read(candidate.velocities());
      const auto distance = [](const Record &a, const Record &b) {
        const double x = f32(a.x) - f32(b.x), y = f32(a.y) - f32(b.y), z = f32(a.z) - f32(b.z);
        return std::sqrt(x * x + y * y + z * z);
      };
      for (unsigned i = 0; i < n; ++i) {
        const double d = distance(rp[i], cp[i]);
        if (!(d <= deviation.position)) { deviation.position = d; deviation.position_step = step; }
        // Rotation angle between normalized orientations: 4 atan2(|a-b|, |a+b|)
        // after aligning signs. Unlike acos of a dot product, it is exact near zero.
        const auto &qa = rp[n + i], &qb = cp[n + i];
        double a4[4] = {f32(qa.x), f32(qa.y), f32(qa.z), f32(qa.w)}, b4[4] = {f32(qb.x), f32(qb.y), f32(qb.z), f32(qb.w)};
        double na = 0, nb = 0, dot = 0;
        for (int k = 0; k < 4; ++k) { na += a4[k] * a4[k]; nb += b4[k] * b4[k]; dot += a4[k] * b4[k]; }
        const double sign = dot < 0 ? -1.0 : 1.0;
        double minus = 0, plus = 0;
        for (int k = 0; k < 4; ++k) {
          const double x = a4[k] / std::sqrt(na), y = sign * b4[k] / std::sqrt(nb);
          minus += (x - y) * (x - y); plus += (x + y) * (x + y);
        }
        deviation.angle = std::max(deviation.angle, 4.0 * std::atan2(std::sqrt(minus), std::sqrt(plus)));
        deviation.linear = std::max(deviation.linear, distance(rv[i], cv[i]));
        deviation.angular = std::max(deviation.angular, distance(rv[n + i], cv[n + i]));
      }
      if (!std::isfinite(deviation.position) || deviation.position > tolerance_position ||
          deviation.angle > tolerance_angle || deviation.linear > tolerance_velocity ||
          deviation.angular > tolerance_velocity)
        throw std::runtime_error("state tolerance exceeded at step " + std::to_string(step) +
                                 ": position " + std::to_string(deviation.position) + " m, angle " +
                                 std::to_string(deviation.angle) + " rad, velocity " +
                                 std::to_string(deviation.linear) + " m/s, angular " +
                                 std::to_string(deviation.angular) + " rad/s");
      if (read(reference.contact_metadata())[0].x != read(candidate.contact_metadata())[0].x)
        ++deviation.contact_count_steps;
      continue;
    }
    equal(reference.poses(), candidate.poses(), reference.poses().count(), "poses", step);
    equal(reference.velocities(), candidate.velocities(), reference.velocities().count(), "velocities", step);
    equal(reference.contact_metadata(), candidate.contact_metadata(), 1, "contact count", step);
    const auto contacts = read(candidate.contact_metadata())[0].x;
    if (contacts) equal(reference.contact_history(), candidate.contact_history(),
                        contacts * ContactCache::records_per_contact, "contact history", step);
    if (force_rejection && (contacts || std::memcmp(original_poses.data(), read(candidate.poses()).data(),
                                                     original_poses.size() * sizeof(Record))))
      throw std::runtime_error("rejected step changed committed state");
  }
  return deviation;
}
// Emit the committed GPU trajectory in a compact, deterministic binary stream.
// This is deliberately outside timed benchmark samples and includes only used
// contact-history records (unused capacity is unspecified).
void dump_trajectory(const Workload &w) {
  static std::ofstream stream;
  if (!stream.is_open()) {
    stream.open(trajectory_file, std::ios::binary | std::ios::trunc);
    if (!stream) throw std::runtime_error("trajectory dump open failed");
    const char magic[] = "FIDGETS-TRAJECTORY\0";
    stream.write(magic, sizeof(magic));
    const std::uint32_t version = 1;
    stream.write(reinterpret_cast<const char *>(&version), sizeof(version));
  }
  auto scene = w.scene;
  scene.world.max_step_halvings = retry_halvings;
  RigidWorld world;
  if (!world.setup(scene, capacities(iterations_per_dispatch)))
    throw std::runtime_error("trajectory dump setup failed");
  const auto write_storage = [&](const Storage &storage, unsigned count) {
    const auto records = read(storage, count);
    stream.write(reinterpret_cast<const char *>(records.data()),
                 std::streamsize(count * sizeof(Record)));
  };
  const std::uint32_t name_size = static_cast<std::uint32_t>(w.name.size());
  const std::uint32_t pose_count = world.poses().count();
  const std::uint32_t velocity_count = world.velocities().count();
  const std::uint32_t total_steps = static_cast<std::uint32_t>(warmup + steps);
  stream.write(reinterpret_cast<const char *>(&name_size), sizeof(name_size));
  stream.write(w.name.data(), name_size);
  stream.write(reinterpret_cast<const char *>(&pose_count), sizeof(pose_count));
  stream.write(reinterpret_cast<const char *>(&velocity_count), sizeof(velocity_count));
  stream.write(reinterpret_cast<const char *>(&total_steps), sizeof(total_steps));
  for (std::uint32_t step = 0; step < total_steps; ++step) {
    world.step();
    const auto clock = read(world.clock());
    const auto metadata = read(world.contact_metadata());
    if (metadata[0].x > world.contact_history().count() / ContactCache::records_per_contact)
      throw std::runtime_error("trajectory contact count exceeds allocated history");
    const std::uint32_t contact_records = metadata[0].x * ContactCache::records_per_contact;
    stream.write(reinterpret_cast<const char *>(clock.data()), sizeof(Record));
    write_storage(world.poses(), pose_count);
    write_storage(world.velocities(), velocity_count);
    stream.write(reinterpret_cast<const char *>(metadata.data()), sizeof(Record));
    if (contact_records) write_storage(world.contact_history(), contact_records);
  }
  stream.flush();
  if (!stream) throw std::runtime_error("trajectory dump write failed");
}
void gpu_run(const Workload &w, Samples &s, int width) {
  auto scene = w.scene;
  scene.world.max_step_halvings = retry_halvings;
  RigidWorld world;
  if (!world.setup(scene, capacities(width)))
    throw std::runtime_error("GPU compute unavailable");
  s.resident_bytes = world.resident_bytes();
  for (int i = 0; i < warmup; ++i)
    world.step();
  glFinish();
  auto before = read(world.clock())[0];
  const auto accepted_before =
      std::uint64_t(before.x) | (std::uint64_t(before.y) << 32);
  if (accepted_before != std::uint64_t(warmup) ||
      !valid(world, w.floor_limit)) {
    s.accepted += accepted_before;
    s.sticky_error |= before.z;
    throw std::runtime_error("GPU serial warmup acceptance validation failed");
  }
  gpu_trace.begin();
  for (int i = 0; i < steps; ++i) {
    TimerQuery query;
    auto a = std::chrono::steady_clock::now();
    glBeginQuery(GL_TIME_ELAPSED, query.id);
    world.step();
    glEndQuery(GL_TIME_ELAPSED);
    auto b = std::chrono::steady_clock::now();
    s.submit.push_back(
        std::chrono::duration<double, std::milli>(b - a).count());
    Fence fence{glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0)};
    if (!fence.value || glGetError() != GL_NO_ERROR)
      throw std::runtime_error("GL completion fence creation failed");
    const auto c = std::chrono::steady_clock::now();
    GLenum wait = GL_TIMEOUT_EXPIRED;
    for (unsigned attempts = 0; attempts < 30 && wait == GL_TIMEOUT_EXPIRED;
         ++attempts)
      wait = glClientWaitSync(fence.value, GL_SYNC_FLUSH_COMMANDS_BIT,
                              1000000000ULL);
    if (wait == GL_TIMEOUT_EXPIRED || wait == GL_WAIT_FAILED)
      throw std::runtime_error("GPU completion fence timed out");
    auto d = std::chrono::steady_clock::now();
    s.wait.push_back(std::chrono::duration<double, std::milli>(d - b).count());
    GLuint64 ns = 0;
    glGetQueryObjectui64v(query.id, GL_QUERY_RESULT, &ns);
    if (glGetError() != GL_NO_ERROR)
      throw std::runtime_error("GL timer query result failed");
    s.complete.push_back(
        std::chrono::duration<double, std::milli>(d - a).count());
    s.gpu.push_back(ns / 1e6);
  }
  auto serial_after = read(world.clock())[0];
  s.dispatches += gpu_trace.sample().dispatches;
  const auto serial_accepted =
      std::uint64_t(serial_after.x) | (std::uint64_t(serial_after.y) << 32);
  if (serial_accepted - accepted_before != std::uint64_t(steps) ||
      !valid(world, w.floor_limit)) {
    s.accepted += serial_accepted - accepted_before;
    s.sticky_error |= serial_after.z;
    throw std::runtime_error(
        "GPU serial accepted-count/floor/sticky-error validation failed");
  }
  s.accepted += serial_accepted - accepted_before;
  s.sticky_error |= serial_after.z;
  if (world.activity_state().count())
    s.active_bodies.push_back(read(world.activity_state())[3].y);
  world.shutdown();

  // Throughput uses an identical, fresh trajectory window.
  if (!world.setup(scene, capacities(width)))
    throw std::runtime_error("GPU compute unavailable for batch run");
  for (int i = 0; i < warmup; ++i)
    world.step();
  glFinish();
  auto batch_before_record = read(world.clock())[0];
  const auto batch_before = std::uint64_t(batch_before_record.x) |
                            (std::uint64_t(batch_before_record.y) << 32);
  if (batch_before != std::uint64_t(warmup) || !valid(world, w.floor_limit)) {
    s.accepted += batch_before;
    s.sticky_error |= batch_before_record.z;
    throw std::runtime_error("GPU batch warmup validation failed");
  }
  gpu_trace.begin();
  auto a = std::chrono::steady_clock::now();
  for (int i = 0; i < steps; ++i)
    world.step();
  glFinish();
  auto b = std::chrono::steady_clock::now();
  s.batch.push_back(std::chrono::duration<double, std::milli>(b - a).count() /
                    steps);
  auto after = read(world.clock())[0];
  s.dispatches += gpu_trace.sample().dispatches;
  const auto accepted_after =
      std::uint64_t(after.x) | (std::uint64_t(after.y) << 32);
  s.accepted += accepted_after - batch_before;
  s.sticky_error |= after.z;
  if (accepted_after - batch_before != std::uint64_t(steps) ||
      !valid(world, w.floor_limit))
    throw std::runtime_error(
        "GPU accepted-count/floor/sticky-error validation failed");
  world.shutdown();
}
bool valid(const fidgets::Box3dWorld &world, float floor) {
  for (std::size_t i = 0; i < world.body_count(); ++i) {
    const auto state = world.state(i);
    if (!std::isfinite(state.position.x) || !std::isfinite(state.position.y) ||
        !std::isfinite(state.position.z) || !std::isfinite(state.velocity.x) ||
        !std::isfinite(state.velocity.y) || !std::isfinite(state.velocity.z) ||
        !std::isfinite(state.angular_velocity.x) ||
        !std::isfinite(state.angular_velocity.y) ||
        !std::isfinite(state.angular_velocity.z) ||
        !std::isfinite(state.rotation.x) || !std::isfinite(state.rotation.y) ||
        !std::isfinite(state.rotation.z) || !std::isfinite(state.rotation.w) ||
        state.position.z < floor)
      return false;
  }
  return true;
}
void gpu_profile_run(const Workload &w) {
  auto scene = w.scene;
  scene.world.max_step_halvings = retry_halvings;
  kernel_profile.install();
  try {
    RigidWorld world;
    if (!world.setup(scene, capacities(iterations_per_dispatch)))
      throw std::runtime_error("GPU compute unavailable for kernel profile");
    for (int i = 0; i < warmup; ++i) world.step();
    glFinish();
    const int profile_steps = std::min(steps, 64);
    kernel_profile.begin(profile_steps);
    for (int i = 0; i < profile_steps; ++i) world.step();
    kernel_profile.end();
    world.shutdown();
    kernel_profile.uninstall();
  } catch (...) {
    kernel_profile.uninstall();
    throw;
  }
}
void color_dual_profile_run(const Workload &w) {
  auto scene = w.scene;
  scene.world.max_step_halvings = retry_halvings;
  color_dual_profile.install();
  try {
    RigidWorld world;
    if (!world.setup(scene, capacities(iterations_per_dispatch)))
      throw std::runtime_error("GPU compute unavailable for color/dual profile");
    for (int i = 0; i < warmup; ++i) world.step();
    glFinish();
    const int profile_steps = std::min(steps, 64);
    color_dual_profile.begin(profile_steps);
    for (int i = 0; i < profile_steps; ++i) world.step();
    color_dual_profile.end();
    world.shutdown();
    color_dual_profile.uninstall();
  } catch (...) {
    color_dual_profile.uninstall();
    throw;
  }
}
// Short, alternating batch windows expose each width to the same trajectory
// and nearby device load. This diagnostic has a completion fence per block.
void interleaved_recheck(const Workload &w) {
  std::array<std::vector<double>, 4> times;
  std::array<std::vector<double>, 3> paired;
  auto scene = w.scene;
  scene.world.max_step_halvings = retry_halvings;
  for (int repeat = 0; repeat < repeats; ++repeat) {
    std::array<RigidWorld, 3> worlds;
    fidgets::Box3dWorld box(w.scene, false);
    for (unsigned index = 0; index < worlds.size(); ++index) {
      if (!worlds[index].setup(scene, capacities(1 << index)))
        throw std::runtime_error("interleaved setup failed");
      for (int i = 0; i < warmup; ++i) worlds[index].step();
    }
    for (int i = 0; i < warmup; ++i) box.step();
    glFinish();
    for (int start = 0; start < steps; start += interleave_block) {
      const int block = start / interleave_block, count = std::min(interleave_block, steps-start);
      std::array<double, 3> ms;
      for (int turn = 0; turn < 3; ++turn) {
        const int index = (turn + block + repeat) % 3;
        const auto begin = std::chrono::steady_clock::now();
        for (int n = 0; n < count; ++n) worlds[index].step();
        glFinish();
        ms[index] = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now()-begin).count() / count;
        times[index].push_back(ms[index]);
      }
      const auto begin = std::chrono::steady_clock::now();
      for (int n = 0; n < count; ++n) box.step();
      times[3].push_back(std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now()-begin).count() / count);
      for (int i = 0; i < 3; ++i) paired[i].push_back(ms[i] / ms[0]);
    }
    for (auto &world : worlds) {
      if (!valid(world, w.floor_limit) || read(world.clock())[0].x != unsigned(warmup+steps))
        throw std::runtime_error("interleaved GPU state failed acceptance");
    }
    if (!valid(box, w.floor_limit)) throw std::runtime_error("interleaved Box3D state invalid");
  }
  for (unsigned i = 0; i < times.size(); ++i) {
    if (i) output << ',';
    output << "{\"backend\":" << q(i==3 ? "Box3D sleep disabled" : "GPU RigidWorld")
           << ",\"samples\":" << times[i].size() << ",\"block_ms_per_step_p50\":" << pct(times[i],.5)
           << ",\"block_ms_per_step_p95\":" << pct(times[i],.95);
    if (i < 3) output << ",\"width\":" << (1 << i)
                      << ",\"paired_ratio_to_1_p50\":" << pct(paired[i],.5);
    output << '}';
  }
}
void box3d_profile_emit(const Workload &w) {
  // This is intentionally a fresh, untimed run paired with the optional GPU
  // kernel trace. It never contributes to the trajectory timing samples.
  fidgets::Box3dWorld world(w.scene, false);
  for (int i = 0; i < warmup; ++i)
    world.step();
  if (!valid(world, w.floor_limit))
    throw std::runtime_error("Box3D kernel-profile warmup validation failed");
  const int profile_steps = std::min(steps, 64);
  fidgets::Box3dStepProfile sum{};
  for (int i = 0; i < profile_steps; ++i) {
    world.step();
    const auto p = world.last_step_profile();
    sum.step += p.step;
    sum.pairs += p.pairs;
    sum.collide += p.collide;
    sum.solve += p.solve;
    sum.constraints += p.constraints;
  }
  if (!valid(world, w.floor_limit))
    throw std::runtime_error("Box3D kernel-profile validation failed");
  const float inv = 1.f / profile_steps;
  output << ",\"box3d_stage_profile\":{\"steps\":" << profile_steps
         << ",\"sleeping\":false,\"substeps\":4"
         << ",\"method\":\"b3World_GetProfile after each Box3dWorld::step\""
         << ",\"mean_ms\":{\"total\":" << sum.step * inv
         << ",\"pairs\":" << sum.pairs * inv
         << ",\"collide\":" << sum.collide * inv
         << ",\"solve\":" << sum.solve * inv
         << ",\"constraints\":" << sum.constraints * inv << "}}";
}
void box_run(const Workload &w, bool sleep, Samples &s) {
  fidgets::Box3dWorld world(w.scene, sleep);
  for (int i = 0; i < warmup; ++i)
    world.step();
  if (!valid(world, w.floor_limit))
    throw std::runtime_error("Box3D serial warmup validation failed");
  for (int i = 0; i < steps; ++i) {
    auto a = std::chrono::steady_clock::now();
    world.step();
    auto b = std::chrono::steady_clock::now();
    s.submit.push_back(
        std::chrono::duration<double, std::milli>(b - a).count());
    s.awake += world.awake_count();
  }
  if (!valid(world, w.floor_limit))
    throw std::runtime_error("Box3D serial validation failed");
  fidgets::Box3dWorld batch(w.scene, sleep);
  for (int i = 0; i < warmup; ++i)
    batch.step();
  if (!valid(batch, w.floor_limit))
    throw std::runtime_error("Box3D batch warmup validation failed");
  auto a = std::chrono::steady_clock::now();
  for (int i = 0; i < steps; ++i)
    batch.step();
  auto b = std::chrono::steady_clock::now();
  s.batch.push_back(std::chrono::duration<double, std::milli>(b - a).count() /
                    steps);
  if (!valid(batch, w.floor_limit))
    throw std::runtime_error("Box3D batch validation failed");
}
void emit(const char *n, const Samples &s) {
  output << "{\"backend\":" << q(n)
         << ",\"host_submit_ms\":{\"p50\":" << pct(s.submit, .5)
         << ",\"p95\":" << pct(s.submit, .95) << "}";
  if (!s.batch.empty())
    output << ",\"batched_ms_per_step\":{\"p50\":" << pct(s.batch, .5)
           << ",\"p95\":" << pct(s.batch, .95) << "}";
  if (!s.gpu.empty())
    output << ",\"completed_ms\":{\"p50\":" << pct(s.complete, .5)
           << ",\"p95\":" << pct(s.complete, .95)
           << "},\"post_submit_wait_ms\":{\"p50\":" << pct(s.wait, .5)
           << ",\"p95\":" << pct(s.wait, .95)
           << "},\"gpu_timeline_ms\":{\"p50\":" << pct(s.gpu, .5)
           << ",\"p95\":" << pct(s.gpu, .95)
           << "},\"accepted_count\":" << s.accepted
           << ",\"sticky_error\":" << s.sticky_error
           << ",\"resident_bytes\":" << s.resident_bytes
           << ",\"submitted_dispatches\":" << s.dispatches;
  if (s.gpu.empty())
    output << ",\"mean_awake\":" << s.awake / (steps * repeats);
  if (!s.active_bodies.empty())
    output << ",\"active_bodies_after_serial_p50\":" << pct(s.active_bodies,.5);
  output << "}";
}
void init() {
  sg_desc d{};
  d.shader_pool_size = 1024;
  d.pipeline_pool_size = 1024;
  d.buffer_pool_size = 4096;
  d.view_pool_size = 8192;
  d.environment = sglue_environment();
  d.logger.func = slog_func;
  sg_setup(&d);
  gpu_trace.install();
  GLint timer_bits = 0;
  glGetQueryiv(GL_TIME_ELAPSED, GL_QUERY_COUNTER_BITS, &timer_bits);
  if (timer_bits <= 0 || glGetError() != GL_NO_ERROR) {
    const std::string failure =
        "{\"failed\":true,\"reason\":\"GL_TIME_ELAPSED unsupported\"}";
    if (!report_file.empty())
      std::ofstream(report_file) << failure << '\n';
    else
      std::puts(failure.c_str());
    std::exit(2);
  }
  const char *r = (const char *)glGetString(GL_RENDERER),
             *v = (const char *)glGetString(GL_VERSION),
             *vendor = (const char *)glGetString(GL_VENDOR);
  std::string renderer = r ? r : "", lower = renderer;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (!allow_software &&
      (renderer.empty() || lower.find("llvmpipe") != std::string::npos ||
       lower.find("softpipe") != std::string::npos ||
       lower.find("swiftshader") != std::string::npos ||
       lower.find("software") != std::string::npos)) {
    const std::string failure =
        "{\"failed\":true,\"reason\":\"software GL renderer rejected\"}";
    if (!report_file.empty())
      std::ofstream(report_file) << failure << '\n';
    else
      std::puts(failure.c_str());
    std::exit(2);
  }
  bool selected = false;
  for (const auto &w :
       fidgets::tests::rigid_benchmark::workloads(steps, warmup))
    selected |= filter.empty() || w.name.find(filter) != std::string::npos;
  if (!selected) {
    const std::string failure =
        "{\"failed\":true,\"reason\":\"no workload matched filter\"}";
    if (!report_file.empty())
      std::ofstream(report_file) << failure << '\n';
    else
      std::puts(failure.c_str());
    std::exit(2);
  }
  output << std::setprecision(9) << "{\"renderer\":" << q(renderer)
         << ",\"version\":" << q(v ? v : "")
         << ",\"vendor\":" << q(vendor ? vendor : "")
         << ",\"dt\":" << fidgets::tests::rigid_benchmark::dt
         << ",\"timing_unit\":\"ms\""
         << ",\"interleaved_block_steps\":" << interleave_block
         << ",\"rendering_in_timed_interval\":false"
         << ",\"backend_order\":" << q(interleave_block ? "rotate three GPU widths every block, then Box3D sleep disabled" : sweep_iterations ? "rotated GPU widths 1,2,4 within each GPU turn; rotated engines by repeat" : "rotated GPU, Box3D off, Box3D on by repeat")
         << ",\"iterations\":12,\"max_halvings\":" << retry_halvings
         << ",\"box3d_substeps\":4,\"gpu_capacity\":{\"colors\":" << colors
         << ",\"rounds\":" << rounds << "},\"gpu_policy\":{\"fused_body_limit\":" << fused_limit
         << ",\"reuse_iteration_pack\":" << (reuse_iteration_pack ? "true" : "false")
         << ",\"pointer_enabled\":" << (pointer_enabled ? "true" : "false")
         << ",\"iterations_per_dispatch\":" << ((sweep_iterations || interleave_block) ? "[1,2,4]" : std::to_string(iterations_per_dispatch))
         << ",\"fused_proposal_reuse\":true"
         << ",\"partition_contacts\":" << (partition_contacts ? "true" : "false")
         << ",\"parallel_islands\":" << (parallel_islands ? "true" : "false")
         << ",\"parallel_constraints\":" << (parallel_constraints ? "true" : "false")
         << ",\"cache_topology\":" << (cache_topology ? "true" : "false")
         << ",\"cached_derivatives\":" << (cached_derivatives ? "true" : "false")
         << ",\"compact_active\":" << (compact_active ? "true" : "false")
         << ",\"sleeping\":" << (gpu_sleep ? "true" : "false")
         << ",\"indirect\":" << (indirect ? "true" : "false")
         << ",\"refit\":" << (refit ? "true" : "false")
         << ",\"resident_iterations\":" << (resident_iterations ? "true" : "false")
         << ",\"spread_contacts\":" << (spread_contacts ? "true" : "false")
         << ",\"tolerances\":{\"position_m\":" << tolerance_position << ",\"angle_rad\":" << tolerance_angle
         << ",\"velocity\":" << tolerance_velocity << "}},\"fixtures\":[";
  bool first = true;
  for (const auto &w :
       fidgets::tests::rigid_benchmark::workloads(steps, warmup)) {
    if (!filter.empty() && w.name.find(filter) == std::string::npos)
      continue;
    const auto cap = capacities(iterations_per_dispatch);
    if (!first)
      output << ',';
    first = false;
    const auto dynamics = std::count_if(
        w.scene.bodies.begin(), w.scene.bodies.end(), [](const auto &body) {
          return body.description.motion == Motion::dynamic;
        });
    output << "{\"name\":" << q(w.name)
           << ",\"bodies\":" << w.scene.bodies.size()
           << ",\"dynamic_bodies\":" << dynamics << ",\"packed_color_path\":"
           << (fused_limit && w.scene.bodies.size() + 1 <= std::min(fused_limit,512) ? "true" : "false")
           << ",\"gpu_capacity\":{\"pairs\":" << cap.pairs
           << ",\"contacts\":" << cap.contacts << ",\"colors\":" << cap.colors
           << ",\"rounds\":" << cap.coloring_rounds << "},\"results\":[";
    if (interleave_block) {
      try {
        interleaved_recheck(w);
      } catch (const std::exception &e) {
        output << "{\"failed\":true,\"reason\":" << q(e.what()) << '}';
        benchmark_failed = true;
      }
      output << "]}";
      continue;
    }
    struct GpuCase {
      int width;
      Samples samples;
      bool failed = false;
      std::string reason;
      std::string name() const {
        return sweep_iterations ? "GPU RigidWorld width " + std::to_string(width) : "GPU RigidWorld";
      }
    };
    std::vector<GpuCase> variants{{iterations_per_dispatch}};
    if (sweep_iterations) variants = {{1}, {2}, {4}};
    Samples a, b;
    bool a_failed = false, b_failed = false;
    std::string a_reason, b_reason;
    const auto record = [&](const char *name, Samples &sample, bool &failed,
                            std::string &reason, const auto &run, int repeat) {
      if (failed)
        return;
      try {
        std::fprintf(stderr, "benchmark fixture=%s backend=%s repeat=%d/%d\n",
                     w.name.c_str(), name, repeat + 1, repeats);
        run(sample);
      } catch (const std::exception &e) {
        benchmark_failed = true;
        failed = true;
        reason = e.what();
      }
    };
    for (int repeat = 0; repeat < repeats; ++repeat) {
      const auto run_gpu = [&] {
        for (unsigned i = 0; i < variants.size(); ++i) {
          auto &variant = variants[(i + repeat) % variants.size()];
          record(variant.name().c_str(), variant.samples, variant.failed, variant.reason,
                 [&](Samples &s) { gpu_run(w, s, variant.width); }, repeat);
        }
      };
      const auto run_a = [&] {
        record(
            "Box3D sleep disabled", a, a_failed, a_reason,
            [&](Samples &s) { box_run(w, false, s); }, repeat);
      };
      const auto run_b = [&] {
        record(
            "Box3D sleep enabled", b, b_failed, b_reason,
            [&](Samples &s) { box_run(w, true, s); }, repeat);
      };
      if (repeat % 3 == 0) {
        run_gpu();
        run_a();
        run_b();
      } else if (repeat % 3 == 1) {
        run_b();
        run_gpu();
        run_a();
      } else {
        run_a();
        run_b();
        run_gpu();
      }
    }
    const auto emit_result = [&](const char *name, const Samples &sample,
                                 bool failed, const std::string &reason) {
      if (!failed) {
        emit(name, sample);
        return;
      }
      output << "{\"backend\":" << q(name)
             << ",\"failed\":true,\"phase\":\"measurement\""
             << ",\"expected_accepted\":" << 2 * steps * repeats
             << ",\"observed_accepted\":" << sample.accepted
             << ",\"sticky_error\":" << sample.sticky_error
             << ",\"reason\":" << q(reason) << "}";
    };
    for (const auto &variant : variants) {
      emit_result(variant.name().c_str(), variant.samples, variant.failed, variant.reason);
      output << ',';
    }
    emit_result("Box3D sleep disabled", a, a_failed, a_reason);
    output << ',';
    emit_result("Box3D sleep enabled", b, b_failed, b_reason);
    output << "]";
    if (verify_trajectory) {
      output << ",\"physics_verification\":[";
      for (const auto &variant : variants) {
        if (&variant != &variants.front()) output << ',';
        output << "{\"iterations_per_dispatch\":" << variant.width;
        try {
          const auto deviation = verify_pair(w, variant.width, false);
          const bool check_rejection = (resident_iterations && w.scene.constraints.empty()) || w.name == "tower_321" || w.name == "tower-stress-active";
          if (check_rejection) verify_pair(w, variant.width, true);
          if (!deviation.exact)
            output << ",\"tolerance_steps\":" << warmup + steps << ",\"max_position_m\":" << deviation.position
                   << ",\"max_position_step\":" << deviation.position_step << ",\"max_angle_rad\":" << deviation.angle
                   << ",\"max_linear_velocity\":" << deviation.linear << ",\"max_angular_velocity\":" << deviation.angular
                   << ",\"contact_count_mismatch_steps\":" << deviation.contact_count_steps;
          output << (deviation.exact ? ",\"bit_exact_steps\":" : ",\"verified_steps\":") << warmup + steps
                 << ",\"rejected_steps_checked\":" << (check_rejection ? 2 : 0);
        } catch (const std::exception &e) {
          benchmark_failed = true;
          output << ",\"failed\":true,\"reason\":" << q(e.what());
        }
        output << '}';
      }
      output << ']';
    }
    if (!trajectory_file.empty()) {
      try {
        dump_trajectory(w);
      } catch (const std::exception &e) {
        benchmark_failed = true;
        output << ",\"trajectory_dump\":{\"failed\":true,\"reason\":"
               << q(e.what()) << '}';
      }
    }
    if (gpu_kernel_profile) {
      try {
        gpu_profile_run(w);
        kernel_profile.emit();
      } catch (const std::exception &e) {
        benchmark_failed = true;
        output << ",\"gpu_kernel_profile\":{\"failed\":true,\"reason\":" << q(e.what()) << '}';
      }
      try {
        box3d_profile_emit(w);
      } catch (const std::exception &e) {
        benchmark_failed = true;
        output << ",\"box3d_stage_profile\":{\"failed\":true,\"reason\":" << q(e.what()) << '}';
      }
    }
    if (profile_color_dual) {
      try {
        color_dual_profile_run(w);
        color_dual_profile.emit();
      } catch (const std::exception &e) {
        benchmark_failed = true;
        output << ",\"gpu_color_dual_profile\":{\"failed\":true,\"reason\":" << q(e.what()) << '}';
      }
    }
    output << "}";
  }
  output << "],\"steps\":" << steps << ",\"repeats\":" << repeats
         << ",\"warmup_steps\":" << warmup << "}";
  std::string s = output.str();
  if (!report_file.empty())
    std::ofstream(report_file) << s << '\n';
  else
    std::puts(s.c_str());
  if (benchmark_failed)
    std::exit(1);
  sapp_request_quit();
}
void cleanup() {
  gpu_trace.uninstall();
  sg_shutdown();
}
} // namespace
sapp_desc sokol_main(int argc, char **argv) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() {
      if (++i >= argc)
        throw std::runtime_error("missing option value");
      return std::string(argv[i]);
    };
    auto flag = [&]() {
      const auto value = next();
      if (value != "0" && value != "1") throw std::runtime_error("policy flag must be 0 or 1");
      return value == "1";
    };
    if (a == "--steps")
      steps = std::stoi(next());
    else if (a == "--repeats")
      repeats = std::stoi(next());
    else if (a == "--warmup")
      warmup = std::stoi(next());
    else if (a == "--workload")
      filter = next();
    else if (a == "--report-file")
      report_file = next();
    else if (a == "--trajectory-file")
      trajectory_file = next();
    else if (a == "--pairs")
      pairs = std::stoi(next());
    else if (a == "--contacts")
      contacts = std::stoi(next());
    else if (a == "--colors")
      colors = std::stoi(next());
    else if (a == "--rounds")
      rounds = std::stoi(next());
    else if (a == "--retry-halvings")
      retry_halvings = std::stoi(next());
    else if (a == "--allow-software")
      allow_software = true;
    else if (a == "--iterations-per-dispatch") iterations_per_dispatch = std::stoi(next());
    else if (a == "--interleave-block") interleave_block = std::stoi(next());
    else if (a == "--sweep-iterations") sweep_iterations = true;
    else if (a == "--verify-trajectory") verify_trajectory = true;
    else if (a == "--gpu-kernel-profile") gpu_kernel_profile = true;
    else if (a == "--profile-color-dual") profile_color_dual = true;
    else if (a == "--reuse-pack") reuse_iteration_pack = flag();
    else if (a == "--resident") resident_iterations = flag();
    else if (a == "--spread-contacts") spread_contacts = flag();
    else if (a == "--perturb-baseline") perturb_baseline = flag();
    else if (a == "--tolerance-position") tolerance_position = std::stod(next());
    else if (a == "--tolerance-angle") tolerance_angle = std::stod(next());
    else if (a == "--tolerance-velocity") tolerance_velocity = std::stod(next());
    else if (a == "--fused-limit") fused_limit = std::stoi(next());
    else if (a == "--cache-topology") cache_topology = flag();
    else if (a == "--cached-derivatives") cached_derivatives = flag();
    else if (a == "--compact-active") compact_active = flag();
    else if (a == "--gpu-sleep") gpu_sleep = flag();
    else if (a == "--indirect") indirect = flag();
    else if (a == "--refit") refit = flag();
    else if (a == "--pointer") pointer_enabled = flag();
    else if (a == "--partition-contacts") partition_contacts = flag();
    else if (a == "--parallel-islands") parallel_islands = flag();
    else if (a == "--parallel-constraints") parallel_constraints = flag();
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      std::exit(2);
    }
  }
  if (steps < 1 || steps > 24000 || repeats < 1 || repeats > 100 ||
      warmup < 0 || warmup > 24000 || pairs < 1 || contacts < 1 || colors < 1 ||
      colors > 64 || rounds < 1 || rounds > 256 || retry_halvings < 0 ||
      interleave_block < 0 || interleave_block > steps ||
      (interleave_block && (gpu_kernel_profile || profile_color_dual || verify_trajectory || sweep_iterations)) ||
      (!trajectory_file.empty() && (sweep_iterations || interleave_block || trajectory_file == report_file)) ||
      (sweep_iterations && (gpu_kernel_profile || profile_color_dual)) ||
      (iterations_per_dispatch != 1 && iterations_per_dispatch != 2 && iterations_per_dispatch != 4) ||
      retry_halvings > 3 || fused_limit < 0 || fused_limit > 512) {
    std::fprintf(stderr, "invalid benchmark limits\n");
    std::exit(2);
  }
  sapp_desc a{};
  a.init_cb = init;
  a.cleanup_cb = cleanup;
  a.width = 64;
  a.height = 64;
  a.window_title = "Fidgets GPU Box3D benchmark";
  a.logger.func = slog_func;
  return a;
}
