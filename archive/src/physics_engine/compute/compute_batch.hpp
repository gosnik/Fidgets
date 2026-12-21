#pragma once
#include "sokol_gfx.h"
namespace fidgets::physics::compute {
// Logical stage boundaries remain intact. Within a batch, ordered dispatches
// share one physical compute pass; no allocation, submission or wait is added.
void begin_compute_pass(const sg_pass *pass);
void end_compute_pass();
class ComputeBatch {
public:
  explicit ComputeBatch(bool enabled = true);
  ~ComputeBatch();
  ComputeBatch(const ComputeBatch &) = delete;
  ComputeBatch &operator=(const ComputeBatch &) = delete;

private:
  bool enabled_;
};
} // namespace fidgets::physics::compute
