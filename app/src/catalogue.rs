//! Names, hints and cameras of the scenes.

use fidgets_physics::cpu::Vec3;

use crate::geometry::OrbitCamera;

pub const SCENES: usize = 25;
/// All mechanisms on one table, and the scene that opens first.
pub const PLAYGROUND: usize = 24;

const TEXTS: [[&str; 2]; SCENES] = [
    ["Elastic lattice", "Grab and stretch the colourful framework."],
    ["Hanging chain curtain", "Sweep through rows of chunky chains."],
    ["Spring platform", "Drop weighted balls onto a suspended platform."],
    ["Collapsing tower", "Pull blocks out or push the tower over."],
    ["Linked folding shapes", "Pull and twist connected panels."],
    ["Suspension bridge", "Pull the deck or roll balls across it."],
    ["Ball-and-bowl tray", "Tilt, swirl and scatter colourful balls."],
    ["Pendulum sculpture", "Pull one or several weights and release."],
    ["Soft block press", "Push a platen down onto squishy shapes."],
    ["Chain reaction table", "Release a ball into levers, ramps and hanging weights."],
    ["Gear board", "Turn a gear, connect different sizes, reverse direction."],
    ["Rainbow sand tray", "Pour colours, rake patterns, dig channels, tilt the tray."],
    ["Slime dish", "Poke, stretch, fold, twist and release."],
    ["AVBD cord lab", "Drag the middle of the cord."],
    ["Shared physics world", "Swing the pendulum into the towers. All assemblies share one world."],
    [
        "Coupled elastic supports",
        "Pull the platform or drop balls. Elastic strands carry the load.",
    ],
    ["Elastic sling", "Drop balls into the sling or pull its swinging supports."],
    ["Rigid collision board", "Drag blocks or the pendulum. Replay to rebuild; orbit to explore."],
    [
        "Elastic mechanism board",
        "Drag bodies or coloured nodes; the elastic link pulls the loaded platform.",
    ],
    [
        "Elastic contact tray",
        "Drag balls or coloured nodes; watch the mesh and supports give under their weight.",
    ],
    [
        "Granular spring tray",
        "Grab a grain or the tray; shake it to make the grains roll together.",
    ],
    [
        "Grain membrane tray",
        "Grab grains or the mesh; their weight pulls on the swinging supports.",
    ],
    ["Material spring plate", "Grab the spring plate to move the soft material; rebuild to reset."],
    [
        "Material press",
        "The driver moves a spring-linked plate to compress the material. Replay starts a \
         fresh cycle; drag to orbit.",
    ],
    [
        "Physics playground",
        "One shared table: mechanisms, elastic structures, rainbow grains and a material dish. \
         Click or touch objects directly to grab them, including grains and slime. Right-drag \
         or use orbit mode to look around.",
    ],
];

pub const STATIONS: [&str; 13] = [
    "Elastic lattice",
    "Chain curtain",
    "Spring platform",
    "Tower",
    "Folding panels",
    "Bridge",
    "Ball bowl",
    "Pendulums",
    "Soft block press",
    "Chain reaction",
    "Gears",
    "Rainbow grains",
    "Material dish",
];

pub fn name(scene: usize) -> &'static str {
    TEXTS[scene][0]
}

pub fn hint(scene: usize) -> &'static str {
    TEXTS[scene][1]
}

/// Whether it is a scene of the resident GPU solver. All of them also run on
/// the CPU.
pub fn is_device(scene: usize) -> bool {
    scene >= 17
}

pub fn solver(scene: usize) -> &'static str {
    match scene {
        0 | 8 => "3D XPBD",
        11 => "Dry DEM",
        12 => "Viscoelastic MPM",
        15 | 16 | 18 | 19 => "AVBD + XPBD",
        17 => "Rigid AVBD",
        20 => "AVBD + DEM",
        21 => "AVBD + XPBD + DEM",
        22 | 23 => "AVBD + MPM",
        PLAYGROUND => "AVBD + DEM + MPM",
        _ => "AVBD",
    }
}

/// The camera of the View button.
pub fn overview(scene: usize) -> OrbitCamera {
    if scene == PLAYGROUND {
        return camera(scene);
    }
    OrbitCamera::default()
}

/// The camera that a scene starts with.
pub fn camera(scene: usize) -> OrbitCamera {
    let mut camera = OrbitCamera { distance: 8.0, ..OrbitCamera::default() };
    let (distance, height) = match scene {
        0 => (5.8, 0.9),
        8 => (6.8, 1.5),
        10 => (6.8, 0.4),
        6 | 11..=13 => (8.0, 0.6),
        20 => (5.0, 0.3),
        21 => (5.0, 1.3),
        22 => (3.0, 0.4),
        23 => (3.8, 1.6),
        _ => (8.0, 1.5),
    };
    camera.distance = distance;
    camera.target.z = height;
    match scene {
        10 => {
            camera.pitch = 1.1;
            camera.yaw = -1.57;
        }
        23 => {
            camera.pitch = 0.18;
            camera.target = Vec3::new(1.42, 1.42, height);
        }
        PLAYGROUND => {
            camera.distance = 43.0;
            camera.max_distance = 60.0;
            camera.target = Vec3::Y;
            camera.pitch = 0.85;
        }
        _ => {}
    }
    camera
}

/// Look at one station of the playground.
pub fn focus(camera: &mut OrbitCamera, station: usize) {
    if station == 12 {
        camera.target = Vec3::new(0.0, 10.0, 0.3);
        camera.distance = 4.0;
        camera.pitch = 1.4;
    } else {
        let [x, y] = [station % 4, station / 4].map(|i| i as f32);
        camera.target = Vec3::new((x - 1.5) * 8.5, (y - 1.0) * 6.5, 1.1);
        camera.distance = 7.0;
        camera.pitch = 0.5;
    }
}
