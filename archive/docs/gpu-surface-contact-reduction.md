# GPU reduction of coincident surface contacts

`compute/surface_contact_reduction.*` consumes validated six-record
`SurfaceNarrowphase` geometry, proxy owners and device collision metadata. It
retains the first authored face at each coincident surface point for each rigid/mesh
pair, matching the CPU rule: squared point distance below `1e-12 m²` and normal
dot product above `.99999`. The proxy owner's first three words identify the mesh;
its fourth word is the surface collision policy. Distinct meshes, rigid bodies,
points and normals remain distinct. Node identity need not coincide: duplicate
geometry within a mesh is handled too.

The stage first stably sorts by authored face proxy using the configured proxy
index width, then stably sorts a 32-bit hash of rigid proxy and full mesh identity.
This keeps the preferred face independent of broadphase candidate order. Ties
within one face retain input order.
One invocation owns each hash bucket and compares each candidate only with
previously retained contacts in that bucket. Full identity comparisons resolve
hash collisions. This implements deterministic greedy selection even when the
approximate coincidence relation is not transitive. Stable compaction in original
raw-contact order copies all six records into a retained output pool.

Storage is linear in configured contact capacity; no dense body/triangle table or
floating-point atomic is used. A bucket can take quadratic comparisons, so its
candidate/comparison visits have an explicit positive bound (default 4096,
maximum 1,048,576). Budget exhaustion sets `traversal_budget_exceeded` (128),
invalidates the whole output and propagates to world rollback. It never silently
truncates contacts. The raw narrowphase pool must fit contacts before reduction.
Highly concentrated meshes may need larger budgets or a future spatial subdivision.

`setup(contacts, proxies, max_visits)` allocates retained sort, compaction, control
and geometry buffers. `build(raw, owners, metadata)` performs no allocation,
upload, count readback or wait. Counts, errors and output publication stay on the
GPU. Metadata retains `{active proxies, retained contacts, sticky error, samples}`.
Diagnostics contain `{input contacts, retained contacts, error, maximum visits}`.
Source allocations must not alias one another or the stage's exposed workspace.
Geometry validation is the upstream narrowphase's responsibility; this stage
additionally guards owner-table indices before dereferencing them.

Input metadata and atomic diagnostic errors occupy separate bindings. Recycled
compute views use read/write declarations for backend dependency tracking; only
immutable parameters remain readonly.
Dispatch boundaries publish errors before sorting/compaction and before the owner
adapter sees the output. Kernels use at most seven storage bindings; generated
headers cover GLSL, HLSL, Metal and WGSL.

World fixtures cover shared edges and vertices, coincident points on disjoint node
sets in one mesh, separate overlapping meshes, nearby distinct points, box
manifolds, reversed winding and rejected-budget state/history/command rollback.
The elastic contact tray further exercises changing contact counts on an eight-face
mesh coupled to rigid supports. Persistent surface feature matching, mesh/self
collision and surface CCD remain separate unfinished requirements.


The DEM surface path also runs this reducer before motion interpolation, contact
key generation, friction history and force evaluation. Cases 77–81 test 129
coincident triangles and adjacent shared-edge triangles reducing to one contact,
separate domains and opposite normals retaining two contacts, and explicit visit
budget rejection. Bounds/broadphase reordering exercises authored-face priority.
