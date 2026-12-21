#pragma once
#include "sokol_gfx.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace fidgets::physics {

// Optional Sokol API instrumentation, installed only for an explicit audit run.
// It measures submitted work, not driver execution time or backend-internal waits.
class GpuTrace {
  public:
    struct Sample {
        std::uint64_t frames = 0, dispatches = 0, draws = 0, allocations = 0;
        std::uint64_t buffer_upload_bytes = 0, state_upload_bytes = 0;
        std::uint64_t compute_uniform_bytes = 0, render_uniform_bytes = 0;
        std::uint64_t max_compute_uniform_bytes_per_frame = 0;
    };
    void install() {
        sg_trace_hooks hooks{};
        hooks.user_data = this;
        hooks.make_buffer = [](const sg_buffer_desc *d, sg_buffer b, void *p) {
            static_cast<GpuTrace *>(p)->created(b, *d);
        };
        hooks.init_buffer = [](sg_buffer b, const sg_buffer_desc *d, void *p) {
            static_cast<GpuTrace *>(p)->created(b, *d);
        };
        hooks.destroy_buffer = [](sg_buffer b, void *p) { static_cast<GpuTrace *>(p)->destroyed(b); };
        hooks.uninit_buffer = hooks.destroy_buffer;
        hooks.update_buffer = [](sg_buffer b, const sg_range *r, void *p) {
            static_cast<GpuTrace *>(p)->uploaded(b, r->size);
        };
        hooks.append_buffer = [](sg_buffer b, const sg_range *r, int, void *p) {
            static_cast<GpuTrace *>(p)->uploaded(b, r->size);
        };
        hooks.write_buffer_transient = [](const sg_write_buffer_desc *d, void *p) {
            static_cast<GpuTrace *>(p)->uploaded(d->dst.buffer, d->src.data.size);
        };
        hooks.write_buffer_unsealed = hooks.write_buffer_transient;
        hooks.begin_pass = [](const sg_pass *pass, void *p) {
            static_cast<GpuTrace *>(p)->compute_ = pass->compute;
        };
        hooks.apply_uniforms = [](int, const sg_range *r, void *p) {
            auto &self = *static_cast<GpuTrace *>(p);
            if (self.recording_) {
                if (self.compute_) {
                    self.sample_.compute_uniform_bytes += r->size;
                    self.frame_compute_uniform_bytes_ += r->size;
                } else {
                    self.sample_.render_uniform_bytes += r->size;
                }
            }
        };
        hooks.dispatch = [](int, int, int, void *p) {
            auto &self = *static_cast<GpuTrace *>(p);
            if (self.recording_)
                ++self.sample_.dispatches;
        };
        hooks.draw = [](int, int, int, void *p) {
            auto &self = *static_cast<GpuTrace *>(p);
            if (self.recording_)
                ++self.sample_.draws;
        };
        hooks.draw_ex = [](int, int, int, int, int, void *p) {
            auto &self = *static_cast<GpuTrace *>(p);
            if (self.recording_)
                ++self.sample_.draws;
        };
        hooks.commit = [](void *p) {
            auto &self = *static_cast<GpuTrace *>(p);
            if (self.recording_) {
                ++self.sample_.frames;
                self.sample_.max_compute_uniform_bytes_per_frame = std::max(
                    self.sample_.max_compute_uniform_bytes_per_frame, self.frame_compute_uniform_bytes_);
                self.frame_compute_uniform_bytes_ = 0;
            }
        };
        previous_ = sg_install_trace_hooks(&hooks);
    }
    void uninstall() { sg_install_trace_hooks(&previous_); }
    void begin() {
        sample_ = {};
        frame_compute_uniform_bytes_ = 0;
        recording_ = true;
    }
    const Sample &sample() const { return sample_; }
    void report(const char *backend, int scene) const {
        const auto features = sg_query_features();
        const auto limits = sg_query_limits();
        // Known constant backend labels supplied by the app contain no JSON escapes.
        std::printf("{\"scope\":\"Sokol API trace; not driver wait or GPU timestamp instrumentation\","
                    "\"backend\":\"%s\",\"scene\":%d,\"compute_available\":%s,"
                    "\"storage_buffer_bindings\":%d,\"frames\":%llu,\"dispatches\":%llu,"
                    "\"draws\":%llu,\"allocations\":%llu,\"buffer_upload_bytes\":%llu,"
                    "\"state_upload_bytes\":%llu,\"compute_uniform_bytes\":%llu,"
                    "\"render_uniform_bytes\":%llu,\"max_compute_uniform_bytes_per_frame\":%llu,"
                    "\"resident_buffer_bytes\":%llu,\"peak_buffer_bytes\":%llu}\n",
                    backend, scene, features.compute ? "true" : "false",
                    limits.max_storage_buffer_bindings_per_stage, ull(sample_.frames),
                    ull(sample_.dispatches), ull(sample_.draws), ull(sample_.allocations),
                    ull(sample_.buffer_upload_bytes), ull(sample_.state_upload_bytes),
                    ull(sample_.compute_uniform_bytes), ull(sample_.render_uniform_bytes),
                    ull(sample_.max_compute_uniform_bytes_per_frame), ull(resident_bytes_), ull(peak_bytes_));
        std::fflush(stdout);
    }

  private:
    struct Buffer {
        std::uint64_t size;
        bool state;
    };
    static unsigned long long ull(std::uint64_t n) { return static_cast<unsigned long long>(n); }
    void created(sg_buffer b, const sg_buffer_desc &desc) {
        if (buffers_.count(b.id))
            return;
        const auto label = desc.label ? desc.label : "";
        const bool state =
            std::strncmp(label, "physics-state-", 14) == 0 || std::strncmp(label, "elastic-xpbd-", 13) == 0 ||
            std::strcmp(label, "avbd-cord-nodes") == 0 || std::strcmp(label, "avbd-cord-edges") == 0;
        const auto size = desc.size ? desc.size : desc.data.size;
        buffers_[b.id] = {size, state};
        resident_bytes_ += size;
        peak_bytes_ = std::max(peak_bytes_, resident_bytes_);
        if (recording_) {
            ++sample_.allocations;
            uploaded(b, desc.data.size);
        }
    }
    void destroyed(sg_buffer b) {
        auto it = buffers_.find(b.id);
        if (it != buffers_.end()) {
            resident_bytes_ -= it->second.size;
            buffers_.erase(it);
        }
    }
    void uploaded(sg_buffer b, std::size_t size) {
        if (recording_) {
            sample_.buffer_upload_bytes += size;
            auto it = buffers_.find(b.id);
            if (it != buffers_.end() && it->second.state)
                sample_.state_upload_bytes += size;
        }
    }
    std::unordered_map<std::uint32_t, Buffer> buffers_;
    Sample sample_;
    sg_trace_hooks previous_{};
    bool recording_ = false, compute_ = false;
    std::uint64_t resident_bytes_ = 0, peak_bytes_ = 0, frame_compute_uniform_bytes_ = 0;
};
} // namespace fidgets::physics
