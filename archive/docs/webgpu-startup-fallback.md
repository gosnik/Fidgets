# WebGPU startup availability and fallback

The reported scene-22 abort was traced in the user's Chrome tab to Sokol's
`WGPU_REQUEST_ADAPTER_STATUS_UNAVAILABLE` panic. It occurred while requesting an
adapter, before application initialization or physics stepping. A fresh GPU-enabled
test session could run the scene, which did not establish support in the user's
existing browser session.

The generated WebGPU shell now requests an adapter with the same default options
as the pinned Sokol backend before loading the engine script. A missing API, null
adapter or rejected request redirects to the sibling WebGL2 application, preserving
the requested scene and URL fragment. The WebGL2 page displays a small fallback
notice. Its physics runs on CPU; WebGPU remains selected when an adapter is available.
No browser security or GPU settings are changed.

CMake configures the shell with the build's actual backend. The engine script sits
in an inert HTML template until the check succeeds, so unsupported startup never
enters the native backend's aborting adapter callback. Both configured shell and
source shell are link dependencies. Adapter/device loss after successful startup
remains a separate lifecycle issue; the preflight is not a device-loss recovery
implementation.

Browser checks injected all three unavailable outcomes and verified preserved
scene 22, no WebGPU engine-script request, a loaded WebGL2 scene, empty error status,
no page errors and successful rebuild. Normal WebGPU scene-22 rendering and
interaction also passed. The user's failed tab was reopened with the repaired
path and visibly rendered scene 22 in WebGL2. The unavailable WebGPU adapter in
that Chrome session is not claimed fixed; the application now handles it without
aborting. The development server remains running on port 8095.
