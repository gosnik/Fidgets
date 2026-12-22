//! The window: controls, camera and picture.

use std::sync::{Arc, Mutex};

use eframe::{
    egui::{self, Color32, PointerButton, RichText, Sense},
    egui_wgpu::{RenderState, WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew},
};
use fidgets_physics::cpu::{LatticeShape, SandTool, SlimeTool, Vec3};
use web_time::Instant;

use crate::{
    audio::Audio,
    catalogue::{self, PLAYGROUND, SCENES},
    geometry::OrbitCamera,
    options::Options,
    render::Renderer,
    simulation::{faster_on_cpu, Gpu, Play, Setup, Simulation},
    toy::Toy,
};

pub const TITLE: &str = "Fidgets - 3D physics playground";
const ACCENT: Color32 = Color32::from_rgb(107, 232, 191);
/// Below the picture.
const FOOTER: f32 = 40.0;
/// The controls beside each other need this much.
const WIDE: f32 = 700.0;

/// What became of the compute shaders.
enum Compute {
    Starting(Arc<Mutex<Option<Result<Gpu, String>>>>),
    Ready(Gpu),
    /// Why everything runs on the CPU.
    Missing(String),
}

/// Frame times that `--audit-frames` reports.
struct Audit {
    frames: u32,
    times: Vec<f64>,
    /// Simulated time after the warmup.
    begin: Option<f64>,
}

pub struct FidgetsApp {
    state: RenderState,
    renderer: Renderer,
    picture: Option<egui::TextureId>,
    compute: Compute,
    options: Options,
    scene: usize,
    simulation: Result<Simulation, String>,
    camera: OrbitCamera,
    audio: Audio,
    paused: bool,
    /// A window that opens in the background plays until it was used and left.
    focused: bool,
    orbit_touch: bool,
    /// The button went down beside all things.
    orbiting: bool,
    gpu_lattice: bool,
    translucent: bool,
    tilt: [f32; 2],
    last: Option<Instant>,
    audit: Option<Audit>,
}

/// Graphics that suit both the window and the solver.
pub fn graphics(webgl: bool) -> WgpuConfiguration {
    let mut setup = WgpuSetupCreateNew::without_display_handle();
    // It checks the arguments of each indirect draw at a high cost.
    setup.instance_descriptor.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    if webgl {
        setup.instance_descriptor.backends = wgpu::Backends::GL;
    }
    WgpuConfiguration { wgpu_setup: WgpuSetup::CreateNew(setup), ..Default::default() }
}

async fn start_compute(state: RenderState) -> Result<Gpu, String> {
    Gpu::new(&state.device, &state.queue).await.map_err(|error| error.to_string())
}

fn style(context: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let karla = egui::FontData::from_static(include_bytes!("../assets/Karla-Regular.ttf"));
    fonts.font_data.insert("Karla".into(), Arc::new(karla));
    fonts.families.entry(egui::FontFamily::Proportional).or_default().insert(0, "Karla".into());
    context.set_fonts(fonts);
    context.set_theme(egui::Theme::Dark);
    context.all_styles_mut(|style| {
        for font in style.text_styles.values_mut() {
            font.size = 18.0;
        }
        style.spacing.item_spacing = egui::vec2(12.0, 12.0);
        style.spacing.button_padding = egui::vec2(10.0, 6.0);
        style.spacing.slider_width = 180.0;
        let visuals = &mut style.visuals;
        visuals.panel_fill = Color32::from_rgb(14, 20, 28);
        visuals.window_fill = Color32::from_rgb(20, 29, 38);
        visuals.selection.bg_fill = Color32::from_rgb(38, 92, 84);
        let widgets = &mut visuals.widgets;
        let [button, hovered] = [Color32::from_rgb(41, 66, 74), Color32::from_rgb(56, 102, 105)];
        for (look, fill) in [
            (&mut widgets.inactive, button),
            (&mut widgets.open, button),
            (&mut widgets.hovered, hovered),
            (&mut widgets.active, hovered),
        ] {
            look.bg_fill = fill;
            look.weak_bg_fill = fill;
            look.corner_radius = 6.into();
        }
        widgets.inactive.fg_stroke.color = Color32::from_rgb(225, 232, 235);
    });
}

impl FidgetsApp {
    pub fn new(context: &eframe::CreationContext<'_>, options: Options) -> Result<Self, String> {
        let state = context.wgpu_render_state.clone().ok_or("no 3D graphics")?;
        style(&context.egui_ctx);
        let info = state.adapter.get_info();
        log::info!("drawing with {} ({})", info.name, info.backend);
        let compute = if options.compute {
            let slot = Arc::new(Mutex::new(None));
            let start = {
                let (slot, state, egui) =
                    (Arc::clone(&slot), state.clone(), context.egui_ctx.clone());
                async move {
                    let result = start_compute(state).await;
                    *slot.lock().unwrap() = Some(result);
                    egui.request_repaint();
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            pollster::block_on(start);
            #[cfg(target_arch = "wasm32")]
            wasm_bindgen_futures::spawn_local(start);
            Compute::Starting(slot)
        } else {
            Compute::Missing("switched off".into())
        };
        let scene = options.first_scene();
        let audit = options.audit_frames.map(|frames| Audit {
            frames,
            times: Vec::new(),
            begin: None,
        });
        Ok(Self {
            renderer: Renderer::new(&state.device, &state.queue),
            state,
            picture: None,
            compute,
            options,
            scene,
            simulation: Err("Starting the solver".into()),
            camera: catalogue::camera(scene),
            audio: Audio::default(),
            paused: false,
            focused: false,
            orbit_touch: scene == 23,
            orbiting: false,
            gpu_lattice: true,
            translucent: true,
            tilt: [0.0; 2],
            last: None,
            audit,
        })
    }

    fn poll_compute(&mut self) {
        let Compute::Starting(slot) = &self.compute else { return };
        let result = slot.lock().unwrap().take();
        if let Some(result) = result {
            self.compute = match result {
                Ok(gpu) => Compute::Ready(gpu),
                Err(error) => {
                    log::warn!("running on the CPU: {error}");
                    Compute::Missing(error)
                }
            };
            self.rebuild();
        }
        if matches!(self.compute, Compute::Missing(_)) && self.simulation.is_err() {
            self.rebuild();
        }
    }

    fn setup(&self) -> Setup {
        Setup {
            index: self.scene,
            gpu: match &self.compute {
                Compute::Ready(gpu) => Some(gpu.clone()),
                _ => None,
            },
            lattice: self.options.lattice,
            gpu_lattice: self.gpu_lattice,
            box3d: self.options.box3d,
            profile: self.options.profile,
        }
    }

    /// Start the scene over with the current choices.
    fn rebuild(&mut self) {
        self.orbiting = false;
        self.tilt = [0.0; 2];
        self.audio.reset();
        let start = Instant::now();
        let build = if self.options.gpu_solver { Simulation::new } else { Simulation::fastest };
        self.simulation = build(self.setup()).map_err(|error| error.to_string());
        match &self.simulation {
            Ok(_) => log::info!("{} took {:?}", catalogue::name(self.scene), start.elapsed()),
            Err(error) => log::error!("{}: {error}", catalogue::name(self.scene)),
        }
        // Don't catch up on the time that this took.
        self.last = None;
    }

    fn select(&mut self, scene: usize) {
        self.scene = scene;
        self.camera = catalogue::camera(scene);
        self.orbit_touch = scene == 23;
        self.rebuild();
    }

    fn release(&mut self) {
        self.orbiting = false;
        if let Ok(simulation) = &mut self.simulation {
            simulation.release();
        }
    }

    fn toy(&mut self) -> Option<&mut Toy> {
        match &mut self.simulation {
            Ok(Simulation { play: Play::Rigid(toy), .. }) => Some(toy),
            _ => None,
        }
    }

    fn top(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("F I D G E T S   /   3D PHYSICS PLAYGROUND").color(ACCENT));
        let mut chosen = None;
        ui.horizontal_wrapped(|ui| {
            let combo = egui::ComboBox::from_id_salt("toy").width(240.0).height(480.0);
            combo.selected_text(catalogue::name(self.scene)).show_ui(ui, |ui| {
                let mut entry = |ui: &mut egui::Ui, scene| {
                    let selected = scene == self.scene;
                    if ui.selectable_label(selected, catalogue::name(scene)).clicked() {
                        chosen = Some(scene);
                    }
                };
                entry(ui, PLAYGROUND);
                ui.separator();
                ui.label(RichText::new("Single toys and test scenes").weak());
                (0..SCENES).filter(|scene| *scene != PLAYGROUND).for_each(|i| entry(ui, i));
            });
            if ui.button(if self.paused { "Resume" } else { "Pause" }).clicked() {
                self.paused = !self.paused;
                self.release();
            }
            if ui.button("Rebuild").clicked() {
                self.release();
                if self.toy().is_some() {
                    // Keep iterations, friction and policy.
                    self.toy().unwrap().reset();
                    self.tilt = [0.0; 2];
                } else {
                    self.rebuild();
                }
            }
            let nudge = match self.scene {
                17..=23 => "Replay",
                9 => "Release ball",
                _ => "Nudge",
            };
            if ui.add_enabled(!self.paused, egui::Button::new(nudge)).clicked() {
                if let Ok(simulation) = &mut self.simulation {
                    if let Err(error) = simulation.nudge() {
                        log::error!("{error}");
                    }
                }
            }
            if ui.button("View").clicked() {
                self.camera = catalogue::overview(self.scene);
            }
        });
        #[cfg(feature = "box3d")]
        self.backend(ui, &mut chosen);
        if let Some(scene) = chosen {
            self.select(scene);
        }
        ui.label(catalogue::hint(self.scene));
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.orbit_touch, "Orbit with touch");
            if ui.available_width() > WIDE - 200.0 {
                let help = "Right-drag or orbit mode to look around. Scroll to zoom.";
                ui.label(RichText::new(help).weak());
            }
        });
    }

    #[cfg(feature = "box3d")]
    fn backend(&mut self, ui: &mut egui::Ui, chosen: &mut Option<usize>) {
        ui.horizontal_wrapped(|ui| {
            let names = ["Existing solvers", "Box3D rigid toys"];
            let mut box3d = self.options.box3d;
            let combo = egui::ComboBox::from_label("Physics backend").width(200.0);
            combo.selected_text(names[usize::from(box3d)]).show_ui(ui, |ui| {
                ui.selectable_value(&mut box3d, false, names[0]);
                ui.selectable_value(&mut box3d, true, names[1]);
            });
            if box3d != self.options.box3d {
                self.options.box3d = box3d;
                let fits = !box3d || crate::simulation::suits_box3d(self.scene);
                *chosen = Some(if fits { self.scene } else { 14 });
            }
            let used = self.toy().filter(|toy| toy.uses_box3d()).map(|toy| toy.step_ms);
            if let Some(time) = used {
                ui.label(format!("4 substeps / sleep enabled / {time:.3} ms per physics step"));
            } else if self.options.box3d {
                ui.label("This scene uses the existing solvers. Choose a rigid toy to use Box3D.");
            }
        });
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let scene = self.scene;
        let Ok(simulation) = &mut self.simulation else { return };
        if scene == PLAYGROUND {
            ui.horizontal_wrapped(|ui| {
                let combo = egui::ComboBox::from_label("Focus station").width(240.0).height(480.0);
                combo.selected_text("Choose a toy").show_ui(ui, |ui| {
                    for (station, name) in catalogue::STATIONS.into_iter().enumerate() {
                        if ui.selectable_label(false, name).clicked() {
                            catalogue::focus(&mut self.camera, station);
                        }
                    }
                });
                if let Play::Rigid(toy) = &simulation.play {
                    let rate = 100.0 * toy.simulation_rate();
                    ui.label(format!("Simulation speed: {rate:.0}%"));
                }
            });
        }
        let is_gpu_material =
            matches!(&simulation.play, Play::Device(device) if device.has_gpu_material());
        let bare = match &simulation.play {
            Play::Rigid(_) => ![2, 5, 6, 10, 15, 16].contains(&scene),
            Play::Device(_) => scene == PLAYGROUND,
            Play::Lattice(lattice) => !lattice.is_press(),
            Play::GpuLattice(_) | Play::Cord(_) => true,
            Play::Sand(_) | Play::Slime(_) => false,
        };
        let mut row = |ui: &mut egui::Ui| {
            ui.horizontal_wrapped(|ui| match &mut simulation.play {
                Play::Rigid(toy) => rigid_controls(ui, scene, toy, &mut self.tilt, &mut self.audio),
                Play::Device(device) => {
                    let verb = match scene {
                        17 | 18 | 22 => "Swing",
                        19 => "Roll",
                        20 => "Shake",
                        21 => "Nudge",
                        23 => {
                            ui.label("Press, hold, release, rest.");
                            return;
                        }
                        _ => return,
                    };
                    for (side, direction) in [("left", -1.0), ("right", 1.0)] {
                        if ui.button(format!("{verb} {side}")).clicked() {
                            device.swing(direction);
                        }
                    }
                }
                Play::Lattice(lattice) if lattice.is_press() => {
                    let slider = egui::Slider::new(&mut lattice.platen, 0.5..=1.7);
                    ui.add(slider.fixed_decimals(2).text("Press height"));
                }
                Play::Sand(sand) => {
                    if tilt_sliders(ui, &mut self.tilt) {
                        sand.tilt = self.tilt;
                    }
                    let tools = [
                        (SandTool::Rake, "Rake"),
                        (SandTool::Dig, "Dig"),
                        (SandTool::Pour, "Pour"),
                    ];
                    choose(ui, "Tool", &mut sand.tool, &tools);
                    let colors = ["Coral", "Mint", "Violet", "Gold", "Blue", "Pink"];
                    let colors: Vec<_> = (0..).zip(colors).collect();
                    choose(ui, "Colour", &mut sand.color, &colors);
                    ui.checkbox(&mut sand.sieve, "Sieve");
                    if ui.button("Pour handful").clicked() {
                        (0..20).for_each(|i| sand.pour(Vec3::Z * (2.4 + i as f32 * 0.16)));
                    }
                }
                Play::Slime(slime) => {
                    let tools = [
                        (SlimeTool::Pull, "Pull / fold"),
                        (SlimeTool::Poke, "Poke"),
                        (SlimeTool::Twist, "Twist"),
                    ];
                    choose(ui, "Touch", &mut slime.tool, &tools);
                }
                _ => {}
            });
        };
        if !bare {
            ui.add_enabled_ui(!self.paused, &mut row);
        }
        if is_gpu_material && self.renderer.has_translucent_material() {
            ui.checkbox(&mut self.translucent, "Translucent");
        }
        if scene == 0 {
            let shapes = LatticeShape::LATTICES.map(|shape| (shape, shape.name()));
            let mut shape = self.options.lattice;
            ui.horizontal(|ui| choose(ui, "Lattice shape", &mut shape, &shapes));
            if shape != self.options.lattice {
                self.options.lattice = shape;
                self.rebuild();
            }
        }
    }

    fn faults(&mut self, ui: &mut egui::Ui) {
        let simulation = match &mut self.simulation {
            Ok(simulation) => simulation,
            Err(error) => {
                ui.label(error.as_str());
                return;
            }
        };
        if self.scene == PLAYGROUND {
            ui.label(if simulation.is_gpu() {
                "Shared GPU simulation: mechanisms, spring networks, grains and material."
            } else {
                "Shared CPU simulation: compute shaders are unavailable or switched off."
            });
        }
        if let Some(fault) = simulation.fault().map(str::to_owned) {
            ui.label(format!("Physics paused: {fault}"));
            if ui.button("Retry physics").clicked() {
                simulation.retry();
            }
            ui.label("Release the toy and retry, or use Rebuild to start again.");
        }
    }

    fn details(&mut self, ui: &mut egui::Ui) {
        if self.scene == 0 && matches!(self.compute, Compute::Ready(_)) {
            let mut gpu = self.gpu_lattice;
            if ui.checkbox(&mut gpu, "GPU XPBD").changed() {
                self.gpu_lattice = gpu;
                self.rebuild();
            }
        }
        // The steps of scene 21 are too short for the GPU.
        let choice = faster_on_cpu(self.scene) && self.scene != 21;
        if choice && matches!(self.compute, Compute::Ready(_)) {
            let label = "GPU solver (slower for a scene of this size)";
            if ui.checkbox(&mut self.options.gpu_solver, label).changed() {
                self.rebuild();
            }
        }
        if let Compute::Missing(reason) = &self.compute {
            ui.label(format!("No compute shaders: {reason}."));
        }
        if self.scene == 13 {
            ui.label("Cord: 12 AVBD iterations; distance constraints only, no contacts.");
        }
        let scene = self.scene;
        if let Some(toy) = self.toy().filter(|toy| !toy.uses_box3d()) {
            toy_details(ui, scene, toy);
        }
        ui.horizontal_wrapped(|ui| {
            let camera = &mut self.camera;
            let limit = camera.max_distance;
            for (value, range, digits, name) in [
                (&mut camera.yaw, -3.14..=3.14, 2, "Orbit"),
                (&mut camera.pitch, 0.08..=1.45, 2, "Elevation"),
                (&mut camera.distance, 1.0..=limit, 1, "Distance"),
            ] {
                ui.add(egui::Slider::new(value, range).fixed_decimals(digits).text(name));
            }
        });
    }

    fn viewport(&mut self, ui: &mut egui::Ui) {
        let size = (ui.available_size() - egui::vec2(0.0, FOOTER)).max(egui::vec2(1.0, 160.0));
        let (area, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let (delta, scroll, zoom, touches) = ui.input(|input| {
            let touches = input.multi_touch().map(|touch| touch.translation_delta);
            (input.pointer.delta(), input.smooth_scroll_delta.y, input.zoom_delta(), touches)
        });
        if response.contains_pointer() {
            // One notch is 50 points.
            let zoom = scroll / 50.0 + zoom.ln() * 8.0;
            if zoom != 0.0 {
                self.camera.zoom(zoom);
            }
        }
        let aspect = size.x / size.y;
        let position = ui.input(|input| input.pointer.latest_pos());
        let ray = position.map(|position| {
            let at = (position - area.min) / size;
            self.camera.ray(2.0 * at.x - 1.0, 1.0 - 2.0 * at.y, aspect)
        });
        let down = ui.input(|input| input.pointer.primary_down());
        let pressed = response.contains_pointer()
            && ui.input(|input| input.pointer.button_pressed(PointerButton::Primary));
        if !down || touches.is_some() || self.paused {
            self.orbiting = false;
            if let Ok(simulation) = &mut self.simulation {
                if simulation.is_holding() {
                    simulation.release();
                }
            }
        } else if let (Some(ray), Ok(simulation), false) =
            (ray, &mut self.simulation, self.orbit_touch)
        {
            if pressed {
                let held = simulation.press(ray);
                self.orbiting = !held && self.scene == PLAYGROUND;
            } else {
                simulation.drag(ray);
            }
        }
        let holding = self.simulation.as_ref().is_ok_and(Simulation::is_holding);
        let turns = response.dragged_by(PointerButton::Secondary)
            || response.dragged_by(PointerButton::Primary)
                && (self.orbit_touch || self.orbiting)
                && !holding;
        if let Some(delta) = touches.or(turns.then_some(delta)) {
            self.camera.orbit(delta.x, delta.y);
        }

        let Ok(simulation) = &self.simulation else { return };
        let material = match &simulation.play {
            Play::Device(device) => device.material_skin(self.translucent),
            _ => None,
        };
        let pixels = size * ui.ctx().pixels_per_point();
        let (view, is_new) =
            self.renderer.draw(&self.camera, pixels.into(), simulation.draw(), material);
        let (device, filter) = (&self.state.device, wgpu::FilterMode::Linear);
        let mut painter = self.state.renderer.write();
        let id = match self.picture {
            Some(id) => {
                if is_new {
                    painter.update_egui_texture_from_wgpu_texture(device, view, filter, id);
                }
                id
            }
            None => painter.register_native_texture(device, view, filter),
        };
        drop(painter);
        self.picture = Some(id);
        let whole = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        ui.painter().image(id, area, whole, Color32::WHITE);
    }

    fn footer(&self, ui: &mut egui::Ui) {
        let Ok(simulation) = &self.simulation else { return };
        let processor = if simulation.is_gpu() { "GPU" } else { "CPU" };
        let backend = self.state.adapter.get_info().backend;
        let mut text = format!("{} / {processor}   |   {backend}", simulation.solver());
        if let Play::Device(device) = &simulation.play {
            if device.is_preparing() {
                text += "   |   Preparing the GPU solver";
            } else if device.pending >= device.timestep() {
                text += &format!("   |   Simulation catching up: {:.2} s queued", device.pending);
            }
        }
        ui.label(RichText::new(text).weak());
    }

    /// Record the time of a frame. Skips the first ones, which build pipelines.
    fn audit(&mut self, elapsed: f64, context: &egui::Context) {
        let Some(audit) = &mut self.audit else { return };
        audit.times.push(elapsed * 1000.0);
        let warmup = 60;
        let time = self.simulation.as_ref().ok().and_then(Simulation::time);
        if audit.times.len() == warmup {
            audit.begin = time;
        }
        if audit.times.len() < audit.frames as usize + warmup {
            return;
        }
        let mut times = audit.times.split_off(warmup);
        let wall = times.iter().sum::<f64>() / 1000.0;
        let pace = audit.begin.zip(time).map(|(begin, end)| (end - begin) / wall);
        let pace = pace.map_or(String::new(), |pace| format!(", {pace:.2} of real time"));
        times.sort_by(f64::total_cmp);
        let at = |share: f64| times[((times.len() - 1) as f64 * share) as usize];
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let fault = match &self.simulation {
            Ok(simulation) => simulation.fault().unwrap_or("none"),
            Err(error) => error,
        };
        let report = format!(
            "{}: {} frames, mean {mean:.2} ms, median {:.2} ms, 95% {:.2} ms, worst {:.2} ms, \
             {}{pace}, fault: {fault}",
            catalogue::name(self.scene),
            times.len(),
            at(0.5),
            at(0.95),
            at(1.0),
            if self.simulation.as_ref().is_ok_and(Simulation::is_gpu) { "GPU" } else { "CPU" },
        );
        #[cfg(not(target_arch = "wasm32"))]
        println!("{report}");
        #[cfg(target_arch = "wasm32")]
        log::info!("{report}");
        self.audit = None;
        context.send_viewport_cmd(egui::ViewportCommand::Close);
    }
}

fn choose<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut T,
    options: &[(T, &str)],
) {
    let current = options.iter().find(|(option, _)| option == value).map_or("", |(_, name)| name);
    egui::ComboBox::from_label(label).selected_text(current).show_ui(ui, |ui| {
        for (option, name) in options {
            ui.selectable_value(value, *option, *name);
        }
    });
}

fn tilt_sliders(ui: &mut egui::Ui, tilt: &mut [f32; 2]) -> bool {
    let mut changed = false;
    for (value, name) in tilt.iter_mut().zip(["Tilt X", "Tilt Y"]) {
        let slider = egui::Slider::new(value, -0.4..=0.4).fixed_decimals(2).text(name);
        changed |= ui.add(slider).changed();
    }
    changed
}

fn rigid_controls(
    ui: &mut egui::Ui,
    scene: usize,
    toy: &mut Toy,
    tilt: &mut [f32; 2],
    audio: &mut Audio,
) {
    match scene {
        2 | 5 | 15 | 16 => {
            for (name, density) in [("Light ball", 1.0), ("Heavy ball", 5.0)] {
                if ui.button(name).clicked() {
                    toy.drop_ball(density);
                }
            }
            if scene == 16 && ui.button("Block").clicked() {
                toy.drop_block();
            }
        }
        6 if tilt_sliders(ui, tilt) => toy.set_tilt(tilt[0], tilt[1]),
        10 => {
            let joined = toy.gears_connected();
            if ui.button(if joined { "Disconnect gears" } else { "Connect gears" }).clicked() {
                toy.toggle_gears();
            }
            ui.label("12 : 20 : 12 teeth. Drag either side to reverse.");
            ui.checkbox(&mut audio.enabled, "Sound");
        }
        _ => {}
    }
}

fn toy_details(ui: &mut egui::Ui, scene: usize, toy: &mut Toy) {
    ui.horizontal_wrapped(|ui| {
        ui.add(egui::Slider::new(&mut toy.iterations, 1..=40).text("Iterations"));
        ui.add(egui::Slider::new(&mut toy.friction, 0.0..=2.0).fixed_decimals(2).text("Friction"));
    });
    let mut policy = *toy.world.policy();
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut policy.sleeping, "CPU sleep");
        ui.checkbox(&mut policy.adaptive_iterations, "Adaptive iterations");
        ui.checkbox(&mut policy.preflight, "CPU preflight");
        ui.checkbox(&mut policy.profiling, "CPU profiling");
    });
    if policy != *toy.world.policy() {
        toy.set_policy(policy);
    }
    let world = &toy.world;
    if policy.profiling {
        let profile = world.profile();
        let [total, save, collide, solve, other] =
            [profile.total, profile.checkpoint, profile.collision, profile.solve, profile.domains]
                .map(|time| time.as_secs_f64() * 1000.0);
        ui.label(format!(
            "CPU {total:.3} ms: save {save:.3}, collide {collide:.3}, solve {solve:.3}, \
             soft and loose parts {other:.3}"
        ));
        ui.label(format!(
            "CPU: {}/{} awake, {} forces, {} contacts, {} iterations",
            profile.awake_bodies,
            profile.bodies,
            profile.forces,
            profile.contacts,
            profile.iterations
        ));
    }
    if scene >= 15 {
        let coupling = world.coupling();
        let end = if coupling.converged { "converged" } else { "budget reached" };
        let (error, iterations) = (coupling.error, coupling.iterations);
        ui.label(format!("Interface: {error:.6} m / {iterations} iterations / {end}"));
    }
    let collisions = world.collision_statistics();
    if scene == 16 {
        let contacts = world.surface_contacts().len();
        let warm = collisions.warm_started_contacts;
        ui.label(format!("Sling: {contacts} contacts / {warm} warm starts"));
    }
    let step = world.last_step_report();
    let (attempts, substeps) = (step.attempts, step.committed_substeps);
    ui.label(format!("Step: {attempts} attempts / {substeps} accepted substeps"));
    let (pairs, surface) = (collisions.candidates, collisions.surface_candidates);
    ui.label(format!("Broadphase: {pairs} rigid pairs / {surface} surface candidates"));
}

impl eframe::App for FidgetsApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_compute();
        // egui smooths its time. The worlds need the real one, also over slow
        // frames.
        let now = Instant::now();
        let elapsed = self.last.replace(now).map_or(0.0, |last| (now - last).as_secs_f64());
        let was_paused = self.paused;
        let focused = ui.input(|input| input.focused);
        if self.focused && !focused && self.audit.is_none() {
            self.release();
            self.paused = true;
        }
        self.focused = focused;
        let margin = egui::Margin::symmetric(22, 20);
        let frame = egui::Frame::central_panel(ui.style()).inner_margin(margin);
        egui::CentralPanel::default().frame(frame).show(ui, |ui| {
            self.top(ui);
            self.controls(ui);
            self.faults(ui);
            egui::CollapsingHeader::new("Physics & camera").show(ui, |ui| self.details(ui));
            self.viewport(ui);
            self.footer(ui);
        });
        if let Ok(simulation) = &mut self.simulation {
            let paused = was_paused || self.paused;
            simulation.advance(elapsed, paused);
            if let (10, Play::Rigid(toy)) = (self.scene, &simulation.play) {
                self.audio.frame(toy.gear_angle(), paused);
            }
        }
        if elapsed > 0.0 {
            self.audit(elapsed, ui.ctx());
        }
        ui.ctx().request_repaint();
    }

    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        visuals.panel_fill.to_normalized_gamma_f32()
    }
}
