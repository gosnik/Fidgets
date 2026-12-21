// Linux OpenGL benchmark interposer. Capture one continuous active-tower world
// twice: "records" for topology and cache decisions, "time" for queue times.
// See gpu-box3d-comparison.md for the command and file format.
#define _GNU_SOURCE
#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum phase { unrelated, legacy_begin, legacy_check, legacy_end, island_begin, island_end };
enum { steps = 160, schedules = 3 * steps };
static enum phase phase;
static unsigned started, finished, written;
static GLuint queries[schedules][2];
static FILE *output;
static int timing;

static void initialize(void) {
    const char *mode = getenv("FIDGETS_SCHEDULE_CAPTURE");
    const char *path = getenv("FIDGETS_SCHEDULE_OUTPUT");
    if (!mode || !path || (strcmp(mode, "records") && strcmp(mode, "time"))) abort();
    timing = !strcmp(mode, "time");
    output = fopen(path, timing ? "w" : "wb");
    if (!output) abort();
    if (timing) glGenQueries(2 * schedules, &queries[0][0]);
}

static int has_block(GLuint program, const char *name) {
    return glGetProgramResourceIndex(program, GL_SHADER_STORAGE_BLOCK, name) != GL_INVALID_INDEX;
}

void glUseProgram(GLuint program) {
    static PFNGLUSEPROGRAMPROC real;
    if (!real) real = (PFNGLUSEPROGRAMPROC)dlsym(RTLD_NEXT, "glUseProgram");
    real(program);
    phase = unrelated;
    if (!program || finished == schedules) return;
    // Resolve each program only once. GL introspection between timestamp
    // markers can otherwise starve the queue and distort the measurement.
    static unsigned char known[65536];
    if (program >= sizeof known) abort();
    if (!known[program]) {
        const char *blocks[] = {"cache_reset_meta", "cache_input_vertices",
                                "cache_adjacency_source", "island_input_vertices", "finish_plan"};
        enum phase kind = unrelated;
        for (unsigned i = 0; i < 5; ++i)
            if (has_block(program, blocks[i])) { kind = (enum phase)(i + 1); break; }
        known[program] = (unsigned char)(kind + 1);
    }
    phase = (enum phase)(known[program] - 1);
}

static void read_records(unsigned binding, uint32_t *words, size_t count) {
    GLint buffer = 0, bytes = 0;
    glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, binding, &buffer);
    glBindBuffer(GL_COPY_READ_BUFFER, (GLuint)buffer);
    glGetBufferParameteriv(GL_COPY_READ_BUFFER, GL_BUFFER_SIZE, &bytes);
    if (count > (size_t)bytes / 16) abort();
    if (count) glGetBufferSubData(GL_COPY_READ_BUFFER, 0, (GLsizeiptr)(16 * count), words);
}

static void record_inputs(unsigned index) {
    uint32_t meta[4], probe[4];
    GLint previous;
    glGetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    read_records(2, meta, 1);
    read_records(phase == legacy_check ? 5 : 6, probe, 1);
    // One header per build. Only the union schedule needs a graph snapshot.
    uint32_t header[] = {index, probe[2], probe[3], meta[0], meta[1], meta[2], meta[3]};
    if (fwrite(header, sizeof header, 1, output) != 1) abort();
    if (index % 3 == 0) {
        for (unsigned binding = 0; binding < 2; ++binding) {
            unsigned count = meta[binding];
            uint32_t *data = calloc(count ? count : 1, 16);
            if (!data) abort();
            read_records(binding, data, count);
            if (fwrite(data, 16, count, output) != count) abort();
            free(data);
        }
    }
    glBindBuffer(GL_COPY_READ_BUFFER, (GLuint)previous);
}

void glDispatchCompute(GLuint x, GLuint y, GLuint z) {
    static PFNGLDISPATCHCOMPUTEPROC real;
    if (!real) real = (PFNGLDISPATCHCOMPUTEPROC)dlsym(RTLD_NEXT, "glDispatchCompute");
    if (!output) initialize();
    if (finished == schedules) { real(x, y, z); return; }
    if (phase == legacy_begin || phase == island_begin) {
        if (started != finished) abort();
        if (timing) glQueryCounter(queries[started][0], GL_TIMESTAMP);
        ++started;
    }
    real(x, y, z);
    if (!timing && (phase == legacy_check || phase == island_begin))
        record_inputs(finished);
    if (phase == legacy_end || phase == island_end) {
        if (started != finished + 1) abort();
        if (timing) glQueryCounter(queries[finished][1], GL_TIMESTAMP);
        ++finished;
    }
}

void glFinish(void) {
    static void (*real)(void);
    if (!real) real = (void (*)(void))dlsym(RTLD_NEXT, "glFinish");
    real();
    if (!output) return;
    // Drain only at synchronization points the uninstrumented benchmark uses.
    if (timing) while (written < finished) {
        GLuint64 a, b;
        glGetQueryObjectui64v(queries[written][0], GL_QUERY_RESULT, &a);
        glGetQueryObjectui64v(queries[written][1], GL_QUERY_RESULT, &b);
        fprintf(output, "%u %llu\n", written, (unsigned long long)(b - a));
        ++written;
    }
    fflush(output);
}
