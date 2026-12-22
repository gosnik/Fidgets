//! Start options, from the command line or the address of the page.

use fidgets_physics::cpu::LatticeShape;

use crate::{
    catalogue::{PLAYGROUND, SCENES},
    device::Profile,
};

pub const HELP: &str = "\
Usage: fidgets [--OPTION VALUE]...
A browser takes the same options in the address, as in ?scene=3.

  --scene 0..24         scene to open, 24 is the playground
  --lattice-shape 0..9  shape of the elastic lattice, also --shape
  --physics avbd|box3d  solver of the rigid toys (box3d needs that feature)
  --compute on|off      off runs everything on the CPU
  --solver fastest|gpu  gpu runs the scenes 17 to 23 on the GPU, too, but not 21
  --renderer webgl2     do not use WebGPU (browser only)
  --audit-frames N      report timings of N frames, then quit

Tuning of the GPU playground:
  --iterations 1..40  --retries 0..3  --budget 1..64  --timestep_us 125..16000
  --grain_scale 1..7  --grain_damping 100..2000 (thousandths)
  --grain_drop_mm 0..220  --pointer_stiffness 10..1000
  --material_scale 1..16  --coarse_material 0|1";

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// Which scene was asked for, if any.
    pub scene: Option<usize>,
    pub lattice: LatticeShape,
    pub box3d: bool,
    pub compute: bool,
    /// Prefer the GPU, also for scenes that are faster on the CPU.
    pub gpu_solver: bool,
    pub webgl: bool,
    pub audit_frames: Option<u32>,
    pub profile: Profile,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            scene: None,
            lattice: LatticeShape::Cube,
            box3d: false,
            compute: true,
            gpu_solver: false,
            webgl: false,
            audit_frames: None,
            profile: Profile::default(),
        }
    }
}

impl Options {
    /// The scene to open first.
    pub fn first_scene(&self) -> usize {
        self.scene.unwrap_or(if self.box3d { 14 } else { PLAYGROUND })
    }

    /// Set one option. Numbers are held within their range.
    pub fn set(&mut self, name: &str, value: &str) -> Result<(), String> {
        let number = |low: i64, high: i64| {
            let parsed = value.trim().parse::<f64>().ok().filter(|number| number.is_finite());
            let number = parsed.ok_or_else(|| format!("--{name} expects a number"))?;
            Ok::<_, String>((number.trunc() as i64).clamp(low, high))
        };
        let choice = |names: [&str; 2]| {
            let found = names.iter().position(|name| *name == value);
            let [first, second] = names;
            found.ok_or_else(|| format!("--{name} expects {first} or {second}"))
        };
        let profile = &mut self.profile;
        match name {
            "scene" => self.scene = Some(number(0, SCENES as i64 - 1)? as usize),
            "shape" | "lattice-shape" => {
                let last = LatticeShape::LATTICES.len() as i64 - 1;
                self.lattice = LatticeShape::LATTICES[number(0, last)? as usize];
            }
            "physics" => {
                self.box3d = choice(["avbd", "box3d"])? == 1;
                if self.box3d && !cfg!(feature = "box3d") {
                    self.box3d = false;
                    return Err("build with the feature box3d to use --physics box3d".into());
                }
            }
            "compute" => self.compute = choice(["on", "off"])? == 0,
            "solver" => self.gpu_solver = choice(["fastest", "gpu"])? == 1,
            "renderer" => self.webgl = choice(["webgpu", "webgl2"])? == 1,
            "audit-frames" => self.audit_frames = Some(number(1, 100_000)? as u32),
            "iterations" => profile.iterations = number(1, 40)? as u32,
            "retries" => profile.retry_halvings = number(0, 3)? as u32,
            "budget" => profile.max_intervals = number(1, 64)? as u32,
            "timestep_us" => profile.timestep = number(125, 16_000)? as f64 / 1.0e6,
            "grain_scale" => profile.grain_scale = number(1, 7)? as f32,
            "grain_damping" => profile.grain_damping = number(100, 2000)? as f32 / 1000.0,
            "grain_drop_mm" => profile.grain_drop = number(0, 220)? as f32 / 1000.0,
            "pointer_stiffness" => profile.pointer_stiffness = number(10, 1000)? as f32,
            "material_scale" => profile.material_scale = number(1, 16)? as f32,
            "coarse_material" => profile.coarse_material = number(0, 1)? == 1,
            _ => return Err(format!("unknown option --{name}")),
        }
        Ok(())
    }

    pub fn from_arguments(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self::default();
        let mut arguments = arguments;
        while let Some(argument) = arguments.next() {
            let name = argument.strip_prefix("--").ok_or(format!("unexpected {argument}"))?;
            let value = arguments.next().ok_or(format!("{argument} expects a value"))?;
            options.set(name, &value)?;
        }
        Ok(options)
    }

    /// From an address such as `?scene=3&shape=2`. Pages ignore what they don't
    /// understand.
    pub fn from_query(query: &str) -> Self {
        let mut options = Self::default();
        for pair in query.trim_start_matches('?').split('&') {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            if let (false, Err(error)) = (pair.is_empty(), options.set(name, value)) {
                log::warn!("{error}");
            }
        }
        options
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Options, String> {
        Options::from_arguments(line.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn arguments_and_addresses_agree() {
        let options = parse("--scene 99 --shape 3 --compute off --timestep_us 5000").unwrap();
        assert_eq!(options.scene, Some(24));
        assert_eq!(options.lattice, LatticeShape::Arch);
        assert_eq!((options.compute, options.profile.timestep), (false, 0.005));
        let query = "?scene=99&shape=3&compute=off&timestep_us=5000&unknown=1&scene=x";
        assert_eq!(Options::from_query(query), options);
        assert_eq!(Options::from_query("").first_scene(), 24);
    }

    #[test]
    fn mistakes_are_reported() {
        for line in ["--scene", "--scene x", "scene 3", "--physics bullet", "--colour red"] {
            assert!(parse(line).is_err(), "{line}");
        }
        assert_eq!(parse("--physics box3d").is_ok(), cfg!(feature = "box3d"));
    }
}
