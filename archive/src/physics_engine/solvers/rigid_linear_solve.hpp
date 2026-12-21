#pragma once
#include "maths.h"
namespace fidgets::physics {
// Exact specialization for uncoupled translation/rotation. Use the same lower
// triangle LDL arithmetic as the retained 6x6 solve; coupled contacts fall
// back.
inline avbd::float3 solve_spd3(avbd::float3x3 a, avbd::float3 b) {
  const float d1 = a[0][0];
  const float l21 = a[1][0] / d1, l31 = a[2][0] / d1;
  const float d2 = a[1][1] - l21 * l21 * d1;
  const float l32 = (a[2][1] - l21 * l31 * d1) / d2;
  const float d3 = a[2][2] - (l31 * l31 * d1 + l32 * l32 * d2);
  const float y2 = b.y - l21 * b.x, y3 = b.z - l31 * b.x - l32 * y2;
  const float z3 = y3 / d3, z2 = y2 / d2 - l32 * z3;
  return {b.x / d1 - l21 * z2 - l31 * z3, z2, z3};
}
inline void solve_rigid_system(avbd::float3x3 linear, avbd::float3x3 angular,
                               avbd::float3x3 cross, avbd::float3 rhs_linear,
                               avbd::float3 rhs_angular,
                               avbd::float3 &dx_linear,
                               avbd::float3 &dx_angular) {
  const bool uncoupled = cross[0][0] == 0 && cross[0][1] == 0 && cross[0][2] == 0 &&
      cross[1][0] == 0 && cross[1][1] == 0 && cross[1][2] == 0 &&
      cross[2][0] == 0 && cross[2][1] == 0 && cross[2][2] == 0;
  if (uncoupled) {
    dx_linear = solve_spd3(linear, rhs_linear);
    dx_angular = solve_spd3(angular, rhs_angular);
  } else {
    avbd::solve(linear, angular, cross, rhs_linear, rhs_angular, dx_linear,
                dx_angular);
  }
}
} // namespace fidgets::physics
