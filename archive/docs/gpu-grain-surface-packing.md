# Resident grain and elastic collision packing

`compute::GrainSurfacePacking` converts the authored world's separate DEM and
XPBD storage layouts into collision/contact samples. State stays on the GPU;
setup uploads only immutable topology, filters and surface ownership. This adapter
is intended to feed bounds, broadphase, sphere–triangle narrowphase and
`SurfaceDemStep` before the mixed rigid/grain/elastic solver advances motion.

For G grains and N nodes, sample count S is G+N. Samples 0..G-1 are grains and
G..S-1 are nodes. Proxies begin with G spheres followed by the configured triangle
faces. A face references three node indices and one generation-checked deformable
domain, with its collision filter, friction coefficient and contact margin.
Grain slot identities come from their dense solver indices and live generations.
Node identities retain their domain-local node index and domain generation.

## Runtime conversion

| Output | Layout |
| --- | --- |
| current | 2S positions/zero and orientations; nodes use identity orientation |
| sample_motion | S velocity.xyz / inverse mass, including fixed-node motion |
| grain_motion | 2S interleaved grain velocity/inverse mass and spin/inverse inertia; node slots zero |
| proxies | P sphere/triangle descriptors with combined sample indices |
| geometry | P live grain radii or immutable triangle margins |
| materials | 2P grain DEM material or triangle friction records |
| filters | P collision filters |
| proxy_identities | P slot/generation/kind/alive records |
| node_identities | S local-node/domain/generation/alive records |
| metadata | Active proxies, contact count (initially zero), sticky errors, active samples |

`pack(input)` uses four capacity-bounded packing passes and a shared error merge.
Grain mass/inertia become inverse response coefficients; input motion, rotation,
material and identity buffers remain bit-exact. Invalid dynamic state reports
`4194304`; unsupported grain identity/liveness reports `4`; mismatched domain
prefixes report `1`. Existing errors remain sticky. Input metadata opaque words
are preserved. Material/filter payload is copied unchanged and validated by the
respective downstream collision/DEM stages.

This initial adapter requires complete grain/node prefixes and live grain slots.
Topology/lifecycle edits require rebuilding the packing configuration. A caller
must not silently use it to turn inactive grains into fixed collision proxies.
`merge_errors(input)` also propagates downstream contact errors back to both
physical domains and checks the retained input allocations. A containing world
must include rigid and contact-history errors in its final transaction gate.

The geometry caller must route only sphere–triangle pairs to surface narrowphase;
the user filters alone do not necessarily exclude grain–grain or face–face pairs.
This adapter does not provide CCD, collision traversal, solver integration,
contact-count policy or accepted-state publication. It owns trial collision
buffers, not a second authoritative simulation state.

## Verification

The existing surface DEM fixture suffix additionally exercises packing in nine
scenarios at G=1,129,257 (N=3G). Successful conversion checks every output word
against CPU-built records, including mixed fixed/dynamic nodes and their prescribed
velocities. Eight frozen input buffers prove that authoritative data is untouched.
The same allocations are packed twice without uploads. Tests cover zero mass,
inactive identity, truncated prefix, negative node inverse mass, invalid rotation,
existing domain errors and a GPU-injected downstream error propagated to both
metadata buffers. These checks do not close authored mixed-world integration or
its platform/basket/sieve acceptance gates.
