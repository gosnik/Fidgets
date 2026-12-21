#!/usr/bin/env python3
"""Generate a pinned-Sokol overlay with GPU-driven GL/WebGPU compute dispatch.

Never modify FetchContent's downloaded source. Replacements intentionally fail
if the pinned API changes, so this extension cannot silently lose hazard handling.
"""
import pathlib
import sys

source = pathlib.Path(sys.argv[1]).read_text()

def replace(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f"Sokol indirect patch anchor changed: {old[:90]!r}")
    source = source.replace(old, new)

replace("typedef struct sg_buffer_usage {\n", "typedef struct sg_buffer_usage {\n    bool indirect_buffer; // Fidgets: storage writes may feed indirect dispatch.\n")
replace("SOKOL_GFX_API_DECL void sg_dispatch(int num_groups_x, int num_groups_y, int num_groups_z);",
        "SOKOL_GFX_API_DECL void sg_dispatch(int num_groups_x, int num_groups_y, int num_groups_z);\n"
        "SOKOL_GFX_API_DECL void sg_dispatch_indirect(sg_buffer buffer, size_t offset);")
replace("    _SG_GL_GPUDIRTY_BUFFER_ALL = _SG_GL_GPUDIRTY_VERTEXBUFFER | _SG_GL_GPUDIRTY_INDEXBUFFER | _SG_GL_GPUDIRTY_STORAGEBUFFER,",
        "    _SG_GL_GPUDIRTY_COMMAND = (1<<6),\n"
        "    _SG_GL_GPUDIRTY_BUFFER_ALL = _SG_GL_GPUDIRTY_VERTEXBUFFER | _SG_GL_GPUDIRTY_INDEXBUFFER | _SG_GL_GPUDIRTY_STORAGEBUFFER | _SG_GL_GPUDIRTY_COMMAND,")
replace("    _SG_XMACRO(glDispatchCompute,                 void, (GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z)) \\\n",
        "    _SG_XMACRO(glDispatchCompute,                 void, (GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z)) \\\n"
        "    _SG_XMACRO(glDispatchComputeIndirect,         void, (GLintptr indirect)) \\\n")
replace("    if (usg->storage_buffer) {\n        res |= (int)WGPUBufferUsage_Storage;\n    }",
        "    if (usg->storage_buffer) {\n        res |= (int)WGPUBufferUsage_Storage;\n    }\n"
        "    if (usg->indirect_buffer) {\n        res |= (int)WGPUBufferUsage_Indirect;\n    }")

anchor = "SOKOL_API_IMPL void sg_end_pass(void) {"
extension = r'''
// Fidgets extension. Counts are GPU-owned; producers must clamp them to the
// device limits. No buffer mapping or host inspection is performed here.
SOKOL_API_IMPL void sg_dispatch_indirect(sg_buffer buffer, size_t offset) {
    SOKOL_ASSERT(_sg.valid);
    if (!_sg.cur_pass.valid || !_sg.next_draw_valid) return;
    _sg_buffer_t* buf = _sg_lookup_buffer(buffer.id);
    if (!buf || buf->slot.state != SG_RESOURCESTATE_VALID ||
        !buf->cmn.usage.storage_buffer || !buf->cmn.usage.indirect_buffer ||
        (offset & 3) || offset > (size_t)buf->cmn.size ||
        (size_t)buf->cmn.size - offset < 12) {
        _SG_ERROR(VALIDATE_DISPATCH_REQUIRED_BINDINGS_OR_UNIFORMS_MISSING);
        return;
    }
    #if defined(SOKOL_DEBUG)
    if (!_sg_validate_dispatch(1, 1, 1)) return;
    #endif
    #if defined(SOKOL_GLCORE)
    if (buf->gl.gpu_dirty_flags & _SG_GL_GPUDIRTY_COMMAND) {
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT);
        buf->gl.gpu_dirty_flags &= (uint8_t)~_SG_GL_GPUDIRTY_COMMAND;
        _sg_stats_inc(gl.num_memory_barriers);
    }
    // This extension owns the previously unused indirect binding point. Avoid
    // a per-dispatch GL state query; release the binding after submission.
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, buf->gl.buf[buf->cmn.active_slot]);
    glDispatchComputeIndirect((GLintptr)offset);
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    #elif defined(SOKOL_WGPU)
    if (_sg.wgpu.uniform.dirty) _sg_wgpu_uniform_system_set_bindgroup();
    wgpuComputePassEncoderDispatchWorkgroupsIndirect(_sg.wgpu.cpass_enc, buf->wgpu.buf, (uint64_t)offset);
    #else
    _SG_ERROR(VALIDATE_DISPATCH_COMPUTEPASS_EXPECTED);
    return;
    #endif
    _sg_stats_inc(num_dispatch);
    // Existing audit hooks retain a dispatch count without pretending the CPU
    // knows device-generated dimensions.
    _SG_TRACE_ARGS(dispatch, -1, -1, -1);
}

'''
replace(anchor, extension + anchor)

destination = pathlib.Path(sys.argv[2])
destination.parent.mkdir(parents=True, exist_ok=True)
if not destination.exists() or destination.read_text() != source:
    destination.write_text(source)
