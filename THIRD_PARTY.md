# What here is by others

Fidgets is licensed under the [MIT License](LICENSE-MIT) or the [Apache License
2.0](LICENSE-APACHE), at your option. These parts have a licence of their own,
which stays with them.

## AVBD

`fidgets-physics`, the crate at the top of this repository, contains a port of
[AVBD Demo3D](https://github.com/savant117/avbd-demo3d) by Chris Giles, at
revision `7701bd427d55ca5d03ea1fdf331912ded9169f4b`. The changed C++ sources are
in [`archive/third_party/avbd`](archive/third_party/avbd/README.md).

- Ported or adapted, each with the notice of the source: `src/cpu/avbd.rs`,
  `src/cpu/collide.rs`, `src/cpu/cord.rs`, `src/cpu/math.rs`, `src/cord.wgsl`,
  `src/coupled_surface.wgsl`, `src/rigid.wgsl`, `src/robot_constraint.wgsl`,
  `src/robot_joint.wgsl` and `src/robot_manifold.wgsl`.
- The other `src/robot_*.wgsl` and `src/large_*.wgsl` files are built around
  these and use the same equations.

The licence of the project:

```text
MIT License

Copyright (c) 2025 Chris Giles

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The notice in each of its source files:

```text
Copyright (c) 2026 Chris Giles

Permission to use, copy, modify, distribute and sell this software
and its documentation for any purpose is hereby granted without fee,
provided that the above copyright notice appear in all copies.
Chris Giles makes no representations about the suitability
of this software for any purpose.
It is provided "as is" without express or implied warranty.
```

`world/`, `bevy/`, `c/` and `contact/` have none of this code.

## Karla

`app/assets/Karla-Regular.ttf` is a font by Jonathan Pinhorn under the [SIL Open
Font License 1.1](app/assets/Karla-OFL.txt). The app contains it.

## Box3D

[Box3D](https://github.com/erincatto/box3d) (MIT, © 2025 Erin Catto) isn't in
this repository. The app links it if its feature `box3d` is on, and then has to
come with its notice. [`world/THIRD_PARTY.md`](world/THIRD_PARTY.md) tells which
two decisions of the new engine came from reading its source.

## PCG

`bevy/src/draw.wesl` spreads numbers with a function by Melissa O'Neill
([PCG](https://www.pcg-random.org), MIT or Apache-2.0), written anew here from
its published constants.

## The archived C++ app

[`archive/`](archive/README.md) downloads Sokol (zlib) and Dear ImGui (MIT) to
build itself, and Box3D for its benchmarks. None of them are in this repository.
The models in `archive/assets` and `app/assets/components.bin` were made for
Fidgets by a script of its own.

## Libraries

Cargo fetches them. All have licences that ask for no more than to keep their
notices: MIT, Apache-2.0, BSD, Zlib, ISC, Unicode, CC0, Boost and the like. Some
come under Apache-2.0 alone, among them parry3d, which finds the contacts, and
winit, which opens windows. So a game that uses Fidgets under the MIT License has
to keep to Apache-2.0 for those.
