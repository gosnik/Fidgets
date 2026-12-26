# Third-party notices

The [engine notes](world/THIRD_PARTY.md) describe the libraries and published
methods used by the physics solver, including the design choices informed by
Box3D.

## PCG

`bevy/src/draw.wesl` spreads numbers with a function by Melissa O'Neill
([PCG](https://www.pcg-random.org), MIT or Apache-2.0), written anew here from
its published constants.

## Libraries

Cargo dependencies have their own licences. For example, the engine uses
parry3d for collision detection and the Bevy examples use winit for windowing.
Both are distributed under Apache-2.0. See the Cargo manifests and lockfiles
in `world/`, `bevy/` and `c/` for the dependencies of each crate.
