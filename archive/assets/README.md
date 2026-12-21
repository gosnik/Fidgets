# Component assets

`components.blend` is the editable Blender source. It contains bevelled blocks,
smooth balls and rods, an open chunky link, a concave bowl with a rolled rim,
12- and 20-tooth gears, UV maps, materials and a studio preview setup. Models are
authored procedurally in Blender by `../tools/build_assets.py`; no stock or AI
artwork is used. `components-preview.png` is rendered by Blender Cycles.

Regenerate from the `fidgets` directory (tested with Blender 5.2.1):

```sh
blender -b --factory-startup --python tools/build_assets.py
```

The script replaces the master `.blend` and exports `components.hpp` plus
`material_channels.png`. The header embeds triangle positions, split normals,
UV coordinates and a 64×64 texture; ordinary native/WASM builds need neither
Blender nor an asset download. R/G/B texture channels provide wood grain,
silicone stipple and glitter respectively. Runtime tint, roughness and opacity
are independent of these swatches. Runtime lighting approximates the Blender
materials; it does not reproduce Cycles shading.

Mesh IDs: block 0, ball 1, rod 2, link 3, bowl 4, gear12 5, gear20 6. Runtime
deformable skins use ID 7. Components are instanced and receive an inverse-
transpose normal transform under nonuniform scaling. The renderer sorts opaque
batches by mesh, translucent objects by distance, and slime skin triangles back
to front. This is conventional alpha blending, without refraction or order-
independent intersecting transparency. Primitive collision proxies are separate
from visual meshes; ring holes do not have toroidal collision geometry.

For hand edits to the `.blend`, export evaluated mesh data using the export
section of the script; running the full generator would recreate the master.
The source generator is the reproducible authoring path for this iteration.

Karla is embedded at CMake configure time from the pinned ImGui dependency.
Its font license is in `Karla-OFL.txt`.
