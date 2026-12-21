#include "compute_batch.hpp"
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
unsigned depth = 0;
bool physical_open = false, logical_open = false;
} // namespace
ComputeBatch::ComputeBatch(bool enabled) : enabled_(enabled) {
  if (enabled_)
    ++depth;
}
ComputeBatch::~ComputeBatch() {
  if (enabled_ && --depth == 0) {
    if (physical_open)
      sg_end_pass();
    physical_open = logical_open = false;
  }
}
void begin_compute_pass(const sg_pass *pass) {
  if (!pass || !pass->compute || logical_open)
    throw std::logic_error("Invalid compute stage boundary");
  if (!physical_open) {
    sg_begin_pass(pass);
    physical_open = true;
  }
  logical_open = true;
}
void end_compute_pass() {
  if (!logical_open)
    throw std::logic_error("Missing compute stage begin");
  logical_open = false;
  if (depth == 0) {
    sg_end_pass();
    physical_open = false;
  }
}
} // namespace fidgets::physics::compute
