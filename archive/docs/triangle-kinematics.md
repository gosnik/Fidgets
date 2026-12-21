# Order-independent triangle spin for DEM contact

The grain/elastic contact law uses an estimate of the moving face's rigid angular
velocity when transporting tangential friction history. The original fit used
only the two edges incident on the first authored vertex. For deforming faces,
changing that vertex changed the least-squares problem and hence the spin used
by the same physical contact.

`coupling/triangle_kinematics.hpp` now exposes `triangle_angular_velocity`. It
fits all three pairwise position and velocity differences. This is equivalent
to removing the face's centroid translation and fitting rigid rotation to all
three vertices with equal weight. With edge differences e and velocity
differences dv, it solves

`sum((dot(e,e) I - e e^T)) * omega = sum(cross(e,dv))`.

All three undirected edges occur once, so vertex permutations and winding
reversal describe the same system. Double-precision assembly and pivoted
elimination avoid unnecessary FP32 cancellation. Back substitution also stays
in double precision until returning the vector. The previous zero-spin fallback
for singular/collinear geometry is retained. CPU and GPU first reject planar
covariance determinants below 1e-12 times the squared covariance trace, using
three times the squared edge cross product to compute that determinant without
cancellation. CPU elimination retains an additional relative pivot cutoff of
1e-12. This is a best-fit rigid component of a deforming face, not an assertion
that all its motion is rigid.

The CPU DEM grain/triangle contact path now uses this shared helper. Tests check
known rigid rotation with translation, all six permutations of a non-rigid
velocity field, translated/scaled geometry and the collinear fallback. The
floating comparison helper rejects nonfinite errors explicitly. All 18 CPU
suites pass, including grain/triangle momentum and existing sieve/rollback tests;
the granular suite also passes in native Debug.

The resident [surface kinematics stage](gpu-surface-kinematics.md) now computes
the corresponding GPU contact motion. Full GPU grain/triangle coupling remains
pending; it does not add GPU collision generation,
barycentric reaction reduction or shared DEM/XPBD acceptance by itself.
