#include "primitives.hpp"
#include "../../../shaders/compute_primitives.glsl.h"
#include <stdexcept>
#include <utility>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(PrimitiveRecord_t));

namespace {
std::uint32_t groups(std::uint32_t n) {
    return (n + Primitives::workgroup_size - 1) / Primitives::workgroup_size;
}
enum Kernel {
    prepare_kernel,
    mark_kernel,
    scan_kernel,
    offset_kernel,
    total_kernel,
    scatter_kernel,
    sorted_kernel,
    small_sort_kernel,
    medium_sort_kernel,
    local_scan_kernel,
    merge_2048_kernel,
    merge_4096_kernel
};
} // namespace
Storage::Storage(Storage &&other) noexcept { *this = std::move(other); }
Storage &Storage::operator=(Storage &&other) noexcept {
    if (this != &other) {
        shutdown();
        buffer_ = std::exchange(other.buffer_, {});
        view_ = std::exchange(other.view_, {});
        count_ = std::exchange(other.count_, 0);
        label_ = std::move(other.label_);
    }
    return *this;
}
bool Storage::setup(std::uint32_t count, const char *label, const Record *initial, bool indirect) {
    sg_buffer_desc desc{};
    desc.usage.indirect_buffer = indirect;
    if (initial) desc.data = {initial, std::size_t(count) * sizeof(Record)};
    return allocate(count, label, desc);
}
bool Storage::setup_upload(std::uint32_t count, const char *label) {
    sg_buffer_desc desc{};
    desc.usage.dynamic_update = true;
    return allocate(count, label, desc);
}
bool Storage::allocate(std::uint32_t count, const char *label, sg_buffer_desc desc) {
    shutdown();
    if (!count || count > Primitives::max_capacity || !sg_query_features().compute)
        return false;
    desc.size = std::size_t(count) * sizeof(Record);
    desc.usage.storage_buffer = true;
    desc.label = label;
    label_ = label ? label : "";
    buffer_ = sg_make_buffer(&desc);
    if (sg_query_buffer_state(buffer_) == SG_RESOURCESTATE_VALID) {
        sg_view_desc view{};
        view.storage_buffer.buffer = buffer_;
        view_ = sg_make_view(&view);
        if (sg_query_view_state(view_) == SG_RESOURCESTATE_VALID) {
            count_ = count;
            return true;
        }
    }
    shutdown();
    return false;
}
void Storage::shutdown() {
    if (view_.id)
        sg_destroy_view(view_);
    if (buffer_.id)
        sg_destroy_buffer(buffer_);
    view_ = {};
    buffer_ = {};
    count_ = 0;
}
bool Primitives::setup(std::uint32_t capacity, const char *label_prefix) {
    shutdown();
    if (!capacity || capacity > max_capacity || !label_prefix || !*label_prefix ||
        !sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 5)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        primitive_prepare_shader_desc(backend), primitive_mark_shader_desc(backend),
        primitive_scan_shader_desc(backend),    primitive_offset_shader_desc(backend),
        primitive_total_shader_desc(backend),   primitive_scatter_shader_desc(backend),
        primitive_sorted_shader_desc(backend),
        capacity <= 32 ? primitive_sort_32_shader_desc(backend)
        : capacity <= 128 ? primitive_sort_128_shader_desc(backend)
        : capacity <= 256 ? primitive_sort_256_shader_desc(backend)
        : capacity <= 512 ? primitive_sort_512_shader_desc(backend)
        : primitive_small_sort_shader_desc(backend),
        capacity <= 2048 ? primitive_sort_2048_fused_shader_desc(backend) : primitive_medium_sort_shader_desc(backend), capacity <= 32 ? primitive_scan_32_shader_desc(backend)
        : capacity <= 128 ? primitive_scan_128_shader_desc(backend)
        : capacity <= 256 ? primitive_scan_256_shader_desc(backend)
        : capacity <= 512 ? primitive_scan_512_shader_desc(backend)
        : capacity <= 1024 ? primitive_scan_1024_shader_desc(backend)
        : primitive_scan_2048_shader_desc(backend),
        primitive_merge_2048_shader_desc(backend), primitive_merge_4096_shader_desc(backend)};
    for (unsigned i = 0; i < shaders_.size(); ++i) {
        shaders_[i] = sg_make_shader(descs[i]);
        if (sg_query_shader_state(shaders_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        sg_pipeline_desc desc{};
        desc.compute = true;
        desc.shader = shaders_[i];
        desc.label = descs[i]->label;
        pipelines_[i] = sg_make_pipeline(&desc);
        if (sg_query_pipeline_state(pipelines_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    const auto label = [label_prefix](const std::string &suffix) {
        return std::string(label_prefix) + suffix;
    };
    bool ok = values_.setup(capacity, label("-values").c_str());
    ok = output_[0].setup(capacity, label("-output-0").c_str()) && ok;
    ok = output_[1].setup(capacity, label("-output-1").c_str()) && ok;
    for (auto n = capacity;; n = groups(n)) {
        levels_.emplace_back();
        auto &level = levels_.back();
        level.size = n;
        ok = level.prefix.setup(
                 n, label(n == capacity ? "-scan-result" : "-prefix-" + std::to_string(levels_.size() - 1))
                        .c_str()) &&
             ok;
        ok = level.totals.setup(groups(n), label("-totals-" + std::to_string(levels_.size() - 1)).c_str()) &&
             ok;
        if (groups(n) == 1)
            break;
    }
    if (!ok) {
        shutdown();
        return false;
    }
    // Every parameter record starts at a portable 256-byte storage-view offset.
    // Slots 0/1 prepare, 2/3 scan/compact, 4..35 radix bits, 36.. scan levels.
    std::vector<Record> parameters((36 + levels_.size()) * 16);
    parameters[0] = {capacity, 0, 0, 0};
    parameters[16] = {capacity, 1, 0, 0};
    parameters[32] = {capacity, 0, 0, 0};
    parameters[48] = {capacity, 2, 0, 0};
    for (unsigned bit = 0; bit < 32; ++bit)
        parameters[(4 + bit) * 16] = {capacity, 1, bit, 0};
    for (unsigned i = 0; i < levels_.size(); ++i)
        parameters[(36 + i) * 16] = {levels_[i].size, 0, 0, 0};
    if (!parameters_.setup(static_cast<std::uint32_t>(parameters.size()), label("-parameters").c_str(),
                           parameters.data())) {
        shutdown();
        return false;
    }
    for (unsigned i = 0; i < 36 + levels_.size(); ++i) {
        sg_view_desc view{};
        view.storage_buffer.buffer = parameters_.buffer();
        view.storage_buffer.offset = i * 256;
        parameter_views_.push_back(sg_make_view(&view));
        if (sg_query_view_state(parameter_views_.back()) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    capacity_ = capacity;
    return true;
}
void Primitives::shutdown() {
    for (auto view : parameter_views_)
        if (view.id)
            sg_destroy_view(view);
    parameter_views_.clear();
    parameters_.shutdown();
    levels_.clear();
    values_.shutdown();
    for (auto &output : output_)
        output.shutdown();
    for (auto &pipeline : pipelines_) {
        if (pipeline.id)
            sg_destroy_pipeline(pipeline);
        pipeline = {};
    }
    for (auto &shader : shaders_) {
        if (shader.id)
            sg_destroy_shader(shader);
        shader = {};
    }
    capacity_ = 0;
}
void Primitives::validate(const Storage &input, const Storage &metadata) const {
    validate_metadata(metadata);
    if (input.count() < capacity_ || input.buffer().id == metadata.buffer().id)
        throw std::invalid_argument("Invalid compute workspace/input/metadata allocation");
    // A returned scan prefix is scratch: the next internal scan overwrites it
    // before scatter could consume it. Radix/compaction outputs are separate.
    for (const auto &level : levels_)
        if (input.buffer().id == level.prefix.buffer().id || input.buffer().id == level.totals.buffer().id)
            throw std::invalid_argument("Input must not alias scan scratch");
}
void Primitives::validate_metadata(const Storage &metadata) const {
    if (!capacity_ || metadata.count() != 1)
        throw std::invalid_argument("Invalid compute workspace/metadata allocation");
    const auto id = metadata.buffer().id;
    if (id == values_.buffer().id || id == output_[0].buffer().id || id == output_[1].buffer().id)
        throw std::invalid_argument("Metadata must not alias workspace scratch");
    for (const auto &level : levels_)
        if (id == level.prefix.buffer().id || id == level.totals.buffer().id)
            throw std::invalid_argument("Metadata must not alias workspace scratch");
}
void Primitives::dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameter_slot,
                          std::uint32_t count) {
    sg_apply_pipeline(pipelines_[kernel]);
    sg_bindings bindings{};
    unsigned i = 0;
    for (auto view : views)
        bindings.views[i++] = view;
    if (parameter_slot >= 0)
        bindings.views[4] = parameter_views_[parameter_slot];
    sg_apply_bindings(&bindings);
    sg_dispatch(count, 1, 1);
}
void Primitives::prepare(const Storage &metadata) { dispatch(prepare_kernel, {metadata.view()}, 0, 1); }
void Primitives::scan(const Storage &input, const Storage &metadata, std::uint32_t mode, std::uint32_t bit) {
    const int parameter_slot = mode == 1 ? 4 + bit : mode == 2 ? 3 : 2;
    if (capacity_ <= 2048) {
        dispatch(local_scan_kernel, {input.view(), metadata.view(), levels_[0].prefix.view()}, parameter_slot, 1);
        return;
    }
    dispatch(mark_kernel, {input.view(), metadata.view(), values_.view()}, parameter_slot, groups(capacity_));
    const Storage *source = &values_;
    unsigned level_index = 0;
    for (auto &level : levels_) {
        dispatch(scan_kernel, {source->view(), level.prefix.view(), level.totals.view()}, 36 + level_index++,
                 groups(level.size));
        source = &level.totals;
    }
    for (std::size_t i = levels_.size() - 1; i > 0; --i) {
        dispatch(offset_kernel, {levels_[i - 1].prefix.view(), levels_[i].prefix.view()}, 36 + i - 1,
                 groups(levels_[i - 1].size));
    }
    dispatch(total_kernel, {levels_.back().totals.view(), metadata.view()}, -1, 1);
}
void Primitives::scatter(const Storage &input, const Storage &output, const Storage &metadata,
                         std::uint32_t mode, std::uint32_t bit) {
    const int parameter_slot = mode == 1 ? 4 + bit : 3;
    dispatch(scatter_kernel, {input.view(), levels_[0].prefix.view(), output.view(), metadata.view()},
             parameter_slot, groups(capacity_));
}
const Storage &Primitives::exclusive_scan(const Storage &input, const Storage &metadata) {
    validate(input, metadata);
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    if (capacity_ > 2048) prepare(metadata);
    scan(input, metadata, 0, 0);
    end_compute_pass();
    return levels_[0].prefix;
}
const Storage &Primitives::compact(const Storage &input, const Storage &metadata) {
    validate(input, metadata);
    auto &output = output_[input.buffer().id == output_[0].buffer().id ? 1 : 0];
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    if (capacity_ > 2048) prepare(metadata);
    scan(input, metadata, 2, 0);
    scatter(input, output, metadata, 2, 0);
    end_compute_pass();
    return output;
}
const Storage &Primitives::radix_sort(const Storage &input, const Storage &metadata, unsigned key_bits) {
    validate(input, metadata);
    if (key_bits < 1 || key_bits > 32)
        throw std::invalid_argument("Radix key width must be 1..32 bits");
    const Storage *source = &input;
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    if (capacity_ > 2048) prepare(metadata);
    // Sort 2,048-record tiles, then merge at most twice for medium allocations.
    // The bound is immutable host configuration; the active count stays on GPU.
    if (capacity_ <= 8192) {
        auto &output = output_[input.buffer().id == output_[0].buffer().id ? 1 : 0];
        dispatch(capacity_ <= 1024 ? small_sort_kernel : medium_sort_kernel,
                 {input.view(), output.view(), metadata.view()}, 3 + key_bits, (capacity_ + 2047) / 2048);
        source = &output;
        for (unsigned width = 2048; width < capacity_; width *= 2) {
            auto &merged = output_[source->buffer().id == output_[0].buffer().id ? 1 : 0];
            dispatch(width == 2048 ? merge_2048_kernel : merge_4096_kernel,
                     {source->view(), merged.view(), metadata.view()}, 3 + key_bits, groups(capacity_));
            source = &merged;
        }
        if (capacity_ > 2048) dispatch(sorted_kernel, {metadata.view()}, -1, 1);
        end_compute_pass();
        return *source;
    }
    for (std::uint32_t bit = 0; bit < key_bits; ++bit) {
        auto &output = output_[source->buffer().id == output_[0].buffer().id ? 1 : 0];
        scan(*source, metadata, 1, bit);
        scatter(*source, output, metadata, 1, bit);
        source = &output;
    }
    dispatch(sorted_kernel, {metadata.view()}, -1, 1);
    end_compute_pass();
    return *source;
}
std::uint64_t Primitives::resident_bytes() const {
    std::uint64_t count = values_.count() + output_[0].count() + output_[1].count() + parameters_.count();
    for (auto &level : levels_)
        count += level.prefix.count() + level.totals.count();
    return count * sizeof(Record);
}
void Primitives::use_output_count(const Storage &metadata) {
    validate_metadata(metadata);
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(prepare_kernel, {metadata.view()}, 1, 1);
    end_compute_pass();
}
} // namespace fidgets::physics::compute
