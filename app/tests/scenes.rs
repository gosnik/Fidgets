//! Every scene runs and shows something on a real device.

use fidgets_app::{
    catalogue::{self, PLAYGROUND, SCENES},
    device::Profile,
    render::Renderer,
    simulation::{Gpu, Play, Setup, Simulation},
    toy::{Rig, Toy},
};
use fidgets_physics::{
    cpu::{LatticeShape, Vec3},
    scene::Scene,
};

const SIZE: [u32; 2] = [960, 600];

struct Desk {
    device: wgpu::Device,
    queue: wgpu::Queue,
    gpu: Gpu,
    renderer: Renderer,
}

impl Desk {
    fn new() -> Self {
        pollster::block_on(async {
            let instance = wgpu::Instance::default();
            let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            });
            let adapter = adapter.await.expect("a graphics device");
            let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
            let gpu = Gpu::new(&device, &queue).await.unwrap();
            let renderer = Renderer::new(&device, &queue);
            Self { device, queue, gpu, renderer }
        })
    }

    fn picture(&mut self, simulation: &Simulation) -> Vec<u8> {
        let camera = catalogue::camera(simulation.setup.index);
        let material = match &simulation.play {
            Play::Device(device) => device.material_skin(true),
            _ => None,
        };
        let size = SIZE.map(|side| side as f32);
        let (view, _) = self.renderer.draw(&camera, size, simulation.draw(), material);
        let texture = view.texture().clone();
        let row = 4 * SIZE[0];
        assert_eq!(row % 256, 0);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * SIZE[1]),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut commands = self.device.create_command_encoder(&Default::default());
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row),
            rows_per_image: None,
        };
        commands.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buffer, layout },
            texture.size(),
        );
        self.queue.submit([commands.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
        self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let pixels = buffer.get_mapped_range(..).unwrap().to_vec();
        pixels
    }

    fn setup(&self, index: usize, on_gpu: bool) -> Setup {
        Setup {
            index,
            gpu: on_gpu.then(|| self.gpu.clone()),
            lattice: LatticeShape::Cube,
            gpu_lattice: true,
            box3d: false,
            profile: Profile::default(),
        }
    }

    /// Frames of a 60 Hz screen, each of which the device finishes.
    fn play(&self, simulation: &mut Simulation, frames: usize) {
        for _ in 0..frames {
            simulation.advance(1.0 / 60.0, false);
            self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        simulation.advance(0.0, true);
    }
}

/// Keep a picture to look at if `FIDGETS_PICTURES` names a folder.
fn keep(name: &str, pixels: &[u8]) {
    let Some(folder) = std::env::var_os("FIDGETS_PICTURES") else { return };
    let mut bytes = format!("P6 {} {} 255\n", SIZE[0], SIZE[1]).into_bytes();
    bytes.extend(pixels.chunks_exact(4).flat_map(|pixel| &pixel[..3]));
    std::fs::write(std::path::Path::new(&folder).join(format!("{name}.ppm")), bytes).unwrap();
}

/// Share of the picture that is not background.
fn covered(pixels: &[u8]) -> f64 {
    let background = &pixels[..3];
    let shown = pixels
        .chunks_exact(4)
        .filter(|pixel| pixel.iter().zip(background).any(|(a, b)| a.abs_diff(*b) > 6));
    shown.count() as f64 / (pixels.len() / 4) as f64
}

fn play_all(on_gpu: bool) {
    let mut desk = Desk::new();
    for index in 0..SCENES {
        let mut simulation = Simulation::new(desk.setup(index, on_gpu)).unwrap();
        let first = desk.picture(&simulation);
        desk.play(&mut simulation, 40);
        let last = desk.picture(&simulation);
        let kind = if on_gpu { "gpu" } else { "cpu" };
        keep(&format!("{index:02}-{kind}"), &last);
        let name = catalogue::name(index);
        assert_eq!(simulation.fault(), None, "{name}");
        let share = covered(&last);
        assert!((0.03..0.98).contains(&share), "{name} covers {share}");
        let gpu_scene = [0, 13].contains(&index) || index >= 17 && index != 21;
        assert_eq!(simulation.is_gpu(), on_gpu && gpu_scene, "{name}");
        // These start at rest.
        if ![9, 10].contains(&index) {
            assert_ne!(first, last, "{name} moves");
        }
    }
}

#[test]
fn every_scene_plays_with_compute_shaders() {
    play_all(true);
}

#[test]
fn every_scene_plays_without_compute_shaders() {
    play_all(false);
}

#[test]
fn the_fastest_processor_keeps_up_and_shows_the_same_scene() {
    let mut desk = Desk::new();
    for index in 17..=23 {
        let name = catalogue::name(index);
        let mut simulation = Simulation::fastest(desk.setup(index, true)).unwrap();
        assert!(!simulation.is_gpu(), "{name}");
        let Play::Device(device) = &simulation.play else { panic!("{name}") };
        assert_eq!(device.has_gpu_material(), index >= 22, "{name}");
        desk.play(&mut simulation, 30);
        let time = simulation.time().unwrap();
        assert!((time - 0.5).abs() < 0.01, "{name} at {time}");
        let picture = desk.picture(&simulation);
        keep(&format!("{index:02}-fastest"), &picture);
        // The same scene on the GPU, with the skin from its own points.
        let mut other = Simulation::new(desk.setup(index, true)).unwrap();
        desk.play(&mut other, 32);
        let other = desk.picture(&other);
        let differing = picture
            .chunks_exact(4)
            .zip(other.chunks_exact(4))
            .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 24));
        let share = differing.count() as f64 / (picture.len() / 4) as f64;
        assert!(share < 0.03, "{name} differs in {share}");
        simulation.rebuild().unwrap();
        let Play::Device(device) = &simulation.play else { panic!("{name}") };
        assert_eq!(device.has_gpu_material(), index >= 22, "{name}");
    }
}

/// Press on the first thing that the camera sees in a grid of points.
fn press_something(simulation: &mut Simulation) -> Option<[f32; 2]> {
    let camera = catalogue::camera(simulation.setup.index);
    let aspect = SIZE[0] as f32 / SIZE[1] as f32;
    let grid = (0..21).flat_map(|y| (0..41).map(move |x| [x, y].map(|i| i as f32)));
    let points = grid.map(|[x, y]| [x / 20.0 - 1.0, 0.8 - y * 0.08]);
    let mut points = points.filter(|[x, y]| x.abs() < 0.9 && y.abs() < 0.9);
    if simulation.setup.index == 11 {
        // The rake may touch down anywhere, also beside the sand.
        return simulation.press(camera.ray(0.0, 0.0, aspect)).then_some([0.0; 2]);
    }
    points.find(|[x, y]| simulation.press(camera.ray(*x, *y, aspect)))
}

fn grab_all(on_gpu: bool) {
    let mut desk = Desk::new();
    let aspect = SIZE[0] as f32 / SIZE[1] as f32;
    for index in 0..SCENES {
        let name = catalogue::name(index);
        let camera = catalogue::camera(index);
        let [mut held, mut free] =
            [0; 2].map(|_| Simulation::new(desk.setup(index, on_gpu)).unwrap());
        if index == 9 {
            // Its ball hangs on a trigger.
            held.nudge().unwrap();
            free.nudge().unwrap();
        }
        // The first view arrives.
        desk.play(&mut held, 6);
        desk.play(&mut free, 6);
        let [x, y] = press_something(&mut held).unwrap_or_else(|| panic!("nothing in {name}"));
        for frame in 1..=20 {
            assert!(held.is_holding(), "{name} lets go in frame {frame}: {:?}", held.fault());
            // Grains that are torn away overlap too much.
            let speed = if index == 21 { 0.004 } else { 0.012 };
            let shift = frame as f32 * speed;
            held.drag(camera.ray(x + shift, y + shift, aspect));
            desk.play(&mut held, 1);
            desk.play(&mut free, 1);
        }
        assert_eq!(held.fault(), None, "{name}");
        let [a, b] = [&held, &free].map(|simulation| desk.picture(simulation));
        let changed = a.iter().zip(&b).filter(|(a, b)| a.abs_diff(**b) > 20).count();
        assert!(changed > 60, "{name} ignores the pointer: {changed}");
        held.release();
        assert!(!held.is_holding(), "{name} holds on");
        desk.play(&mut held, 5);
        assert_eq!(held.fault(), None, "{name}");
    }
}

#[test]
fn every_scene_can_be_grabbed_with_compute_shaders() {
    grab_all(true);
}

#[test]
fn every_scene_can_be_grabbed_without_compute_shaders() {
    grab_all(false);
}

#[test]
fn a_nudge_sets_every_scene_in_motion() {
    let mut desk = Desk::new();
    let mut still = Vec::new();
    for index in (0..17).chain([PLAYGROUND]).filter(|index| *index != 13) {
        let [mut nudged, mut free] =
            [0; 2].map(|_| Simulation::new(desk.setup(index, true)).unwrap());
        desk.play(&mut nudged, 6);
        desk.play(&mut free, 6);
        nudged.nudge().unwrap();
        desk.play(&mut nudged, 25);
        desk.play(&mut free, 25);
        assert_eq!(nudged.fault(), None);
        let [a, b] = [&nudged, &free].map(|simulation| desk.picture(simulation));
        let changed = a.iter().zip(&b).filter(|(a, b)| a.abs_diff(**b) > 20).count();
        still.extend((changed < 60).then_some(index));
    }
    // The archive has nothing to nudge in the bowl either.
    assert_eq!(still, [6]);
}

#[test]
fn the_profile_of_the_playground_matches_the_archive() {
    let archived = include_str!("../../tests/reference/recipes/playground-gpu.fscene");
    let archived = Scene::read(archived).unwrap();
    let mut scene = Toy::new(Rig::Playground).scene().unwrap();
    Profile::default().apply(&mut scene);
    let near = |a: Vec3, b: Vec3| (a - b).abs().max_element() < 2e-6 * (1.0 + a.length());
    let world = (&scene.world, &archived.world);
    assert_eq!(world.0.timestep, world.1.timestep);
    assert_eq!(world.0.iterations, world.1.iterations);
    assert_eq!(world.0.max_step_halvings, world.1.max_step_halvings);
    assert_eq!(world.0.max_substeps, world.1.max_substeps);
    assert_eq!(scene.bodies.len(), archived.bodies.len());
    for ((_, a), (_, b)) in scene.bodies.iter().zip(&archived.bodies) {
        assert!(near(a.position, b.position) && near(a.size, b.size), "{a:?}\n{b:?}");
        assert_eq!((a.motion, a.shape), (b.motion, b.shape));
        assert!((a.density - b.density).abs() <= 1e-5 * a.density);
    }
    assert_eq!(scene.constraints.len(), archived.constraints.len());
    assert_eq!(scene.grains.len(), archived.grains.len());
    for ((_, a), (_, b)) in scene.grains.iter().zip(&archived.grains) {
        assert!(near(a.position, b.position) && (a.radius - b.radius).abs() < 1e-6);
        let [a, b] = [a.material, b.material];
        assert!((a.normal_stiffness / b.normal_stiffness - 1.0).abs() < 1e-5);
        assert!((a.normal_damping / b.normal_damping - 1.0).abs() < 1e-5);
    }
    let [a, b] = [&scene.materials[0], &archived.materials[0]];
    assert_eq!((scene.materials.len(), a.points.len()), (archived.materials.len(), b.points.len()));
    assert!(near(a.grid.origin, b.grid.origin));
    assert_eq!((a.grid.size, a.grid.spacing), (b.grid.size, b.grid.spacing));
    for (a, b) in a.points.iter().zip(&b.points) {
        assert!(near(a.position, b.position), "{a:?}\n{b:?}");
        assert!((a.mass / b.mass - 1.0).abs() < 1e-5);
        let ratio = a.material.shear_modulus / b.material.shear_modulus;
        assert!((ratio - 1.0).abs() < 1e-5, "{ratio}");
    }
}
