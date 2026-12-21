# GPU MPM–rigid impulse exchange

`compute::MpmRigidExchangeStage` evaluates the CPU reference's supplied-contact
inelastic law in parallel. It is independent of contact discovery and impulse
application. Normal impulse cancels closing motion; tangential impulse opposes
slip within the Coulomb limit; a final normal correction repairs closing motion
introduced by anisotropic rotational coupling. Solving for impulse/grid mass
avoids explicitly forming the grid-mass reciprocal. Quaternion normalization
scales by the largest component first to avoid overflow for equivalent scaled
orientations.

Eight interleaved FP32 records describe each contact:

| Record | xyz | w |
| --- | --- | --- |
| 0 | Grid velocity | Grid mass |
| 1 | Body velocity | Body mass; zero means prescribed |
| 2 | Body angular velocity | Friction coefficient |
| 3 | Body centre | Zero |
| 4 | Common application point | Zero |
| 5 | Outward unit normal | Zero |
| 6 | Principal inertia | Zero |
| 7 | Quaternion xyz | Quaternion w |

Three output records contain grid impulse/normal impulse, opposite body linear
impulse/dissipation, and opposite body torque impulse/prescribed-boundary work.
The caller must apply these once to their owners. Separating contacts yield zero
impulse. Metadata uses active count, valid count, sticky errors and an opaque word;
any error invalidates the whole output. Inactive input slots are ignored and their
output slots are cleared. The stage never changes input contact records.

Setup allocates output and hierarchical error-reduction storage for up to 65,536
contacts. Evaluation dispatches contact work, error reduction and publication
without runtime allocation, upload, readback or wait. Errors include invalid
mass/normal/inertia/orientation, capacity overflow and unrepresentable or
energy-increasing response. This is FP32 GPU arithmetic; the CPU reference uses
double intermediates for some products.

The GPU fixture includes 129 contacts spanning mass combinations {0.01, 1, 100},
friction {0, 0.5, 1}, off-centre moment arms and a rotated anisotropic inertia.
Other cases cover prescribed motion, separation, invalid parameters, upstream
errors, overflow, a quaternion scaled by 1e20 and a zero quaternion. Outputs are
compared component-wise with the independently evaluated CPU operator, including
torque, dissipation and work. Poisoned inactive records and repeated evaluation
check bounds and workspace reuse.

The fixture shares `fidgets_mpm_compute_tests` and `mpm_compute_browser.cjs` with
the staged material tests. All 37 combined native GPU/WebGPU cases and all three
builds passed. WebGPU audited 46,973 dispatches with zero runtime allocations,
uploaded bytes, copies, maps or waits. Evidence is under
`build/validation/gpu-mpm-rigid-exchange/`. This is the contact law only: GPU geometry discovery,
contact scheduling, rigid/grid impulse reduction and shared-world coupling remain
required. It does not establish whole-scene friction or material operating ranges.
