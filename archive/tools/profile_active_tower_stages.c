// Linux GL interposer for the active-tower benchmark's first batched timing
// window. Identify phase entries by their linked storage blocks. Allow nested
// helpers (such as sort and scan) to inherit the phase. Only consecutive
// world-begin markers enclose a full step; the trailing partial step is
// discarded. See gpu-box3d-comparison.md for the matching single-fixture
// invocation. Set FIDGETS_PROFILE_ITERATION_SUBPHASES=1 to split the
// iteration window at tile solve, tiled dual, contact publication, and final
// integration dispatch boundaries; the three reported queue buckets share the
// enclosing phase timestamps and therefore sum exactly. Use "sample" to time
// one of 36 iteration intervals per step in rotation, plus the enclosing loop.
// Set --steps to a multiple of 36 (up to 2048) for equally weighted samples.
#define _GNU_SOURCE
#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { kTileSolve, kDualUpdate, kContactPublish, kFinalize };
static int marks, finishes, armed, stage = -1, last = -1, ids[8192], iteration_ids[8192],
                                   stages[8192], iteration_kinds[8192];
static int profile_iteration_subphases, iteration_kind = -1;
static int iteration_active;
static GLuint queries[8192];
static const char *blocks[] = {"begin_collision",   "broad_prepare_refit",
                               "filter_exclusions", "narrow_prepare_settings",
                               "prepare_old",       "timestep_primal",
                               "rc_jadj",           "rc_contacts_source",
                               "finish_working",    "commit_keys"};
static const char *names[] = {"world_and_bounds",
                              "broadphase",
                              "filter",
                              "narrowphase",
                              "cache",
                              "schedule_and_predict",
                              "color_pack",
                              "iterations",
                              "finalize",
                              "commit"};
static const char *iteration_blocks[] = {"rc_contacts_source", "tile_dual_packed",
                                         "publish_root", "finish_working"};
static const char *iteration_names[] = {"tile_solve", "dual_update",
                                        "contacts_publish_through_finalize"};
// Zero is an empty cache slot. A linked program without a phase entry stores
// one.
static int identify(GLuint p) {
  if (!p || p >= 8192)
    return -1;
  if (!ids[p]) {
    int result = -1;
    for (int i = 0; i < 10; i++)
      if (glGetProgramResourceIndex(p, GL_SHADER_STORAGE_BLOCK, blocks[i]) !=
          GL_INVALID_INDEX) {
        result = i;
        break;
      }
    ids[p] = result + 2;
  }
  return ids[p] - 2;
}
static int identify_iteration(GLuint p) {
  if (!profile_iteration_subphases || !p)
    return -1;
  if (p >= 8192)
    return -1;
  if (!iteration_ids[p]) {
    int result = -1;
    for (int i = 0; i < 4; ++i)
      if (glGetProgramResourceIndex(p, GL_SHADER_STORAGE_BLOCK,
                                    iteration_blocks[i]) != GL_INVALID_INDEX) {
        result = i;
        break;
      }
    iteration_ids[p] = result + 2;
  }
  return iteration_ids[p] - 2;
}
void glUseProgram(GLuint p) {
  static PFNGLUSEPROGRAMPROC fn;
  if (!fn)
    fn = dlsym(RTLD_NEXT, "glUseProgram");
  fn(p);
  stage = identify(p);
  iteration_kind = identify_iteration(p);
}
// Four query slots per sampled step: whole-loop start/end and one adjacent
// dispatch interval. Unlabelled work after the last publication belongs to
// that publication until the finalize marker.
static int sparse, sample_step = -1, sample_slot, sample_open, sample_pending;
static int sample_valid = 1, sample_completed;
static void mark_sample(void) {
  if (stage == 0) {
    if (sample_open) sample_valid = 0;
    ++sample_step;
    sample_slot = 0;
    return;
  }
  if (sample_step < 0 || sample_step >= 2048 || iteration_kind < 0) return;
  GLuint *q = queries + 4 * sample_step;
  if (iteration_kind == kTileSolve && sample_slot == 0) {
    glQueryCounter(q[0], GL_TIMESTAMP);
    sample_open = 1;
  }
  if (!sample_open) return;
  if (sample_pending) {
    glQueryCounter(q[2], GL_TIMESTAMP);
    sample_pending = 0;
  }
  if (iteration_kind == kFinalize) {
    glQueryCounter(q[3], GL_TIMESTAMP);
    if (sample_slot != 36) sample_valid = 0;
    ++sample_completed;
    sample_open = 0;
    return;
  }
  if (sample_slot % 3 != iteration_kind) sample_valid = 0;
  if (sample_slot == sample_step % 36) {
    glQueryCounter(q[1], GL_TIMESTAMP);
    sample_pending = 1;
  }
  ++sample_slot;
}
static int compare_u64(const void *a, const void *b) {
  const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}
static double median_ns(uint64_t *values, int n) {
  qsort(values, n, sizeof(*values), compare_u64);
  return 0.5 * ((double)values[(n-1)/2] + (double)values[n/2]);
}
static void report_samples(void) {
  uint64_t intervals[2048], whole[2048], sums[3] = {0}, enclosing = 0;
  if (!sample_valid || sample_completed != sample_step + 1 ||
      sample_completed == 0 || sample_completed % 36 || sample_open) {
    fprintf(stderr, "SPARSE invalid capture (%d complete steps)\n", sample_completed);
    return;
  }
  const int per_slot = sample_completed / 36;
  for (int i = 0; i < sample_completed; ++i) {
    GLuint64 t[4];
    for (int j = 0; j < 4; ++j)
      glGetQueryObjectui64v(queries[4*i+j], GL_QUERY_RESULT, &t[j]);
    intervals[(i % 36) * per_slot + i / 36] = t[2] - t[1];
    whole[i] = t[3] - t[0];
    sums[i % 3] += t[2] - t[1];
    enclosing += whole[i];
  }
  // Each of the 12 slots in a phase was sampled once per 36 steps.
  const double scale = 36.0 / (sample_completed * 1e6);
  double phase_ms[3] = {0};
  for (int slot = 0; slot < 36; ++slot)
    phase_ms[slot % 3] += median_ns(intervals + slot * per_slot, per_slot) / 1e6;
  fprintf(stderr, "SPARSE n=%d tile=%.8f dual=%.8f publish=%.8f sum=%.8f enclosing=%.8f"
                  " mean_tile=%.8f mean_dual=%.8f mean_publish=%.8f mean_enclosing=%.8f\n",
          sample_completed, phase_ms[0], phase_ms[1], phase_ms[2],
          phase_ms[0] + phase_ms[1] + phase_ms[2], median_ns(whole, sample_completed) / 1e6,
          sums[0]*scale, sums[1]*scale, sums[2]*scale, enclosing/(sample_completed*1e6));
}
static void mark(void) {
  if (!armed) return;
  if (sparse) { mark_sample(); return; }
  const int iteration_boundary = profile_iteration_subphases &&
                                 (iteration_kind == kTileSolve || iteration_active);
  const int marker_stage = stage >= 0 ? stage : iteration_boundary ? 7 : -1;
  if (marker_stage >= 0 && (marker_stage != last || iteration_boundary) && marks < 8192) {
    if (!marks && marker_stage != 0)
      return;
    glQueryCounter(queries[marks], GL_TIMESTAMP);
    stages[marks++] = marker_stage;
    iteration_kinds[marks - 1] = iteration_kind;
    last = stage;
    if (iteration_kind == kTileSolve)
      iteration_active = 1;
    else if (iteration_kind == kFinalize)
      iteration_active = 0;
  }
}
void glDispatchCompute(GLuint x, GLuint y, GLuint z) {
  static PFNGLDISPATCHCOMPUTEPROC fn;
  if (!fn)
    fn = dlsym(RTLD_NEXT, "glDispatchCompute");
  mark();
  fn(x, y, z);
}
void glDispatchComputeIndirect(GLintptr o) {
  static PFNGLDISPATCHCOMPUTEINDIRECTPROC fn;
  if (!fn)
    fn = dlsym(RTLD_NEXT, "glDispatchComputeIndirect");
  mark();
  fn(o);
}
void glFinish(void) {
  static void (*fn)(void);
  if (!fn)
    fn = dlsym(RTLD_NEXT, "glFinish");
  fn();
  finishes++;
  if (armed && sparse) {
    report_samples();
    glDeleteQueries(8192, queries);
    armed = 0;
    return;
  }
  if (armed) {
    uint64_t sums[10] = {0}, iteration_sums[3] = {0};
    int iteration_counts[3] = {0}, iteration_other_intervals = 0;
    int n = 0, valid = 1, sequence_valid = 1;
    uint64_t prev = 0;
    int end = marks - 1;
    while (end >= 0 && stages[end] != 0)
      end--;
    for (int i = 0; i <= end; i++) {
      GLuint64 now;
      glGetQueryObjectui64v(queries[i], GL_QUERY_RESULT, &now);
      if (i) {
        sums[stages[i - 1]] += now - prev;
        if (stages[i] == 0)
          ++n;
        if (stages[i] != stages[i - 1] &&
            stages[i] != (stages[i - 1] + 1) % 10)
          valid = sequence_valid = 0;
        if (profile_iteration_subphases && stages[i - 1] == 7) {
          const int k = iteration_kinds[i - 1];
          if (k >= kTileSolve && k <= kContactPublish) {
            iteration_sums[k] += now - prev;
            ++iteration_counts[k];
          } else {
            // Keep every queue interval between the first tile dispatch and
            // finalization in the third bucket.  This covers the final gate
            // and any unlabelled GL transition without leaving a residual.
            iteration_sums[kContactPublish] += now - prev;
            ++iteration_other_intervals;
          }
        }
      }
      prev = now;
    }
    fprintf(stderr, "STAGES complete=%d valid=%d marks=%d", n, valid, marks);
    for (int i = 0; i < 10 && n; i++)
      fprintf(stderr, " %s=%.8f", names[i], sums[i] / 1e6 / n);
    fprintf(stderr, "\n");
    if (profile_iteration_subphases) {
      const uint64_t partition = iteration_sums[kTileSolve] +
                                 iteration_sums[kDualUpdate] +
                                 iteration_sums[kContactPublish];
      const int expected = 12 * n;
      const int partition_valid = n && iteration_counts[kTileSolve] == expected &&
                                  iteration_counts[kDualUpdate] == expected &&
                                  iteration_counts[kContactPublish] == expected &&
                                  partition == sums[7];
      fprintf(stderr, "ITERATION_SUBPHASES complete=%d valid=%d exact=%d sequence=%d"
                      " tile_dispatches=%d dual_dispatches=%d publish_dispatches=%d other_intervals=%d",
              n, valid, partition_valid, sequence_valid, iteration_counts[kTileSolve],
              iteration_counts[kDualUpdate], iteration_counts[kContactPublish],
              iteration_other_intervals);
      for (int i = 0; i < 3 && n; ++i)
        fprintf(stderr, " %s=%.8f", iteration_names[i],
                iteration_sums[i] / 1e6 / n);
      fprintf(stderr, " iterations=%.8f\n", sums[7] / 1e6 / n);
    }
    glDeleteQueries(8192, queries);
    armed = 0;
  } else if (finishes == 2) {
    // The second drain in the single-fixture run immediately precedes the
    // batched series.
    const char *mode = getenv("FIDGETS_PROFILE_ITERATION_SUBPHASES");
    profile_iteration_subphases = mode != NULL;
    sparse = mode && strcmp(mode, "sample") == 0;
    iteration_active = 0;
    glGenQueries(8192, queries);
    armed = 1;
  }
}
