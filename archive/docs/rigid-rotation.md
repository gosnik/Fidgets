# Rigid rotation in the shared CPU world

The shared world's staged AVBD solver now uses orientation-aware inertia,
gyroscopic free prediction and angular-momentum finalisation. Principal moments
remain body-local properties; angular velocity remains the authoritative world-
space state. There is no second persistent momentum array. The independent
vendored AVBD solver is unchanged.

## Inertia and free prediction

For principal inertia `D` and orientation `R`, the world tensor is `R D Rᵀ`.
Its inverse maps world angular impulses back to angular-velocity changes. The
same transforms handle off-centre queued impulses. Local CPU matrix arithmetic
normalises the quaternion in double precision and then returns float state.
This avoids systematically accumulating error from a nearly unit float quaternion.

The torque-free predictor solves Euler's equation in body coordinates with
implicit midpoint:

```text
w̄ = (w₀ + w₁) / 2
D (w₁ − w₀) + h [w̄ × (D w̄)] = 0
R* = R₀ Cayley(h w̄)
```

The matching Cayley reconstruction is essential. Body-coordinate midpoint alone
does not specify a world-momentum-preserving orientation update; this distinction
is discussed in [Simo and Wong's rigid-body integration work](https://onlinelibrary.wiley.com/doi/abs/10.1002/nme.1620310103).
Here the momentum equation gives `D w₁ = Cayley(−h w̄) D w₀`, so reconstructing `R*`
with the inverse rotation preserves the world angular-momentum direction as well
as its magnitude. Dotting the midpoint equation with `w̄` gives the torque-free
energy identity. Those are exact-arithmetic properties of the converged free
predictor, not exact floating-point or arbitrary-contact guarantees.

`solvers/rotation.hpp` uses a bounded Newton solve with a pivoted, nonsymmetric
3×3 Jacobian. It allows eight corrections and a final residual check. The initial
and midpoint angular travel must each be at most 0.5 rad per physical substep;
excess travel, a singular solve or exhausted convergence raises a retryable
`angular_prediction` failure. The existing world retry schedule then restores the
clock interval and tries smaller substeps. This is a free-prediction accuracy
budget, not rotational CCD or a bound on all constraint corrections.

## Contact and joint response

The AVBD angular block uses `I* = R* D R*ᵀ`, frozen at the inertial prediction.
For the current orientation `q`, its small-angle residual is
`d = 2 vec(q inverse(q*))`, using the equivalent shortest quaternion. The angular
inertial gradient is `I* d / h²`; the existing force adapters add their torque
and Hessian/cross terms. The staged method still uses a local quadratic/angular
approximation; this does not turn the full solve into an exact finite-rotation
variational integrator.

After the last iteration:

```text
L₀ = R₀ D R₀ᵀ w₀
Lnew = L₀ + I* d / h
wnew = (Rnew D Rnewᵀ)⁻¹ Lnew
```

Only the correction to the free inertial orientation supplies new angular impulse.
Computing angular velocity from the entire pose displacement would conflate the
midpoint orientation rate with the endpoint velocity and lose the gyroscopic
update. Translational finalisation remains BDF1. Configured damping remains an
explicit dissipative step after both finalisations.

The relative-quaternion calculation pairs double products so identical
orientations give exactly zero residual; zero angular corrections do not repeatedly
renormalise an unchanged pose. These details materially reduce spurious torque
and long-run energy drift in the float-state CPU reference.

Default `AvbdStages` and all `PhysicsWorld` instances use this model. An explicit
`RotationModel::retained_reference` mode exists only for the independent staged/
vendor broadphase-order regression. It retains the original diagonal-inertia and
BDF angular behaviour. Old authored scene files remain readable; they do not pin
an older numerical integrator or promise identical trajectories across engine
revisions. Existing collectibles remain required behaviour regressions.

## Executable checks and limits

`rotation_tests.cpp` validates tensor/inverse transforms, a ten-second free
asymmetric top, trajectory refinement against an independently integrated
continuous Euler/quaternion RK4 ODE, constant applied torque, covariance under a
common rotation of the world, off-centre queued impulses, angular subdivision and
rollback after budget exhaustion. The RK4 reference uses 20,000 steps per second.

A Release sample with a 3 × 1 × 0.3 m freely rotating box measured maximum relative
angular-momentum error about 2.05e-6 and relative kinetic-energy error about 3.70e-6
over ten seconds. The combined orientation/angular-velocity comparison error was
0.00670, 0.00168 and 0.000420 at timesteps 1/30, 1/60 and 1/120 s: approximately
second-order free-trajectory convergence. Applied constant torque produced maximum
angular-impulse error about 1.18e-4 kg m²/s over two seconds. These are named fixture
measurements, not bounds for all inertias, loads or scenes.

The box/surface fixture now includes a 1 kg rectangular 1 × 0.6 × 0.3 m body,
with and without internal elastic surface edges. Both sides exchange momentum;
these cases pass the fixture's 0.002 kg m/s linear and 0.005 kg m²/s angular
residual bounds. The sling's Block control also drops a rectangular body.

This improves the CPU reference. General large-correction geometry refresh,
rotational collision detection, extreme inertia/constraint conditioning and
world-wide energy/penetration acceptance remain open. The GPU world still needs
its own resident rotational state, tensor evaluation, block solver and masked
prediction/retry schedule. The CPU helper's double precision is not a portable
WebGPU kernel implementation; float GPU arithmetic needs separate conditioning,
parity and long-run invariant tests. No GPU state transfer is introduced here.
