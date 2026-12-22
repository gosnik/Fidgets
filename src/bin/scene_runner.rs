//! Runs a `.fscene` file without a window and prints where things end up, after
//! `tools/scene_runner.cpp`.

use std::process::ExitCode;

use fidgets_physics::{
    cpu::Vec3,
    scene::{format_general, Scene, MAX_TEXT},
};

const USAGE: &str = "Usage: scene_runner SCENE_FILE [STEPS or --canonical]";

type Failure = Box<dyn std::error::Error>;

fn positions(points: impl Iterator<Item = Vec3>) -> Result<String, Failure> {
    let mut parts = Vec::new();
    for point in points {
        if !point.is_finite() {
            return Err("the simulation produced a nonfinite position".into());
        }
        let [x, y, z] = point.to_array().map(|x| format_general(x.into(), 9));
        parts.push(format!("[{x},{y},{z}]"));
    }
    Ok(format!("[{}]", parts.join(",")))
}

fn run(arguments: &[String]) -> Result<String, Failure> {
    let (path, mode) = match arguments {
        [path] => (path, "600"),
        [path, mode] => (path, mode.as_str()),
        _ => return Err(USAGE.into()),
    };
    if std::fs::metadata(path)?.len() > MAX_TEXT as u64 {
        return Err("the scene file exceeds 16 MiB".into());
    }
    let scene = Scene::read(&std::fs::read_to_string(path)?)?;
    if mode == "--canonical" {
        return Ok(scene.write()?);
    }
    let steps = mode.parse().ok().filter(|steps| *steps <= 100_000u32);
    let steps = steps.ok_or("the steps must be a number up to 100000")?;
    let instance = scene.instantiate()?;
    let mut world = instance.world;
    for _ in 0..steps {
        world.step()?;
    }
    let bodies =
        positions(instance.bodies.iter().filter_map(|id| Some(world.body(*id)?.position)))?;
    let meshes = instance
        .meshes
        .iter()
        .filter_map(|id| world.mesh(*id))
        .map(|mesh| positions(mesh.nodes().iter().map(|node| node.position)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut materials = Vec::new();
    for material in instance.materials.iter().filter_map(|id| world.mpm(*id)) {
        let points = material.points();
        let mass: f64 = points.iter().map(|point| f64::from(point.mass)).sum();
        let volume: f64 = points
            .iter()
            .map(|point| f64::from(point.rest_volume) * f64::from(point.volume_ratio))
            .sum();
        materials.push(format!(
            "{{\"positions\":{},\"mass\":{},\"volume\":{}}}",
            positions(points.iter().map(|point| point.position))?,
            format_general(mass, 9),
            format_general(volume, 9)
        ));
    }
    Ok(format!(
        "{{\"backend\":\"CPU\",\"steps\":{steps},\"time\":{},\"interaction_groups\":{},\
         \"positions\":{bodies},\"deformables\":[{}],\"mpm\":[{}]}}\n",
        format_general(world.time(), 9),
        world.interaction_groups().len(),
        meshes.join(","),
        materials.join(",")
    ))
}

fn main() -> ExitCode {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
