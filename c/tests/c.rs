//! Compiles the header and the example with the C and C++ compilers of this
//! machine, and runs them.

use std::ffi::OsStr;
use std::fmt::Write;
use std::mem::offset_of;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run(command: &mut Command) -> String {
    let output = command.output().unwrap_or_else(|error| panic!("{command:?}: {error}"));
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    assert!(output.status.success(), "{command:?}\n{}", text(&output.stderr));
    text(&output.stdout)
}

/// Next to this test, where Cargo leaves the library as well.
fn folder() -> PathBuf {
    let folder = std::env::current_exe().unwrap().parent().unwrap().to_owned();
    assert!(folder.join("libfidgets_c.a").exists(), "no library in {}", folder.display());
    folder
}

fn build(source: impl AsRef<OsStr>, name: &str, cpp: bool) -> PathBuf {
    let (folder, root) = (folder(), Path::new(env!("CARGO_MANIFEST_DIR")));
    let program = folder.join(name);
    let mut command = Command::new(if cpp { "c++" } else { "cc" });
    let language = if cpp { ["-xc++", "-std=c++11"] } else { ["-xc", "-std=c99"] };
    command.args(language).args(["-Wall", "-Wextra", "-Werror", "-pedantic", "-O1", "-I"]);
    command.arg(root.join("include")).arg(source).args(["-xnone"]);
    command.arg(folder.join("libfidgets_c.a")).args(["-lm", "-lpthread", "-ldl", "-o"]);
    run(command.arg(&program));
    program
}

#[test]
fn the_tour_works() {
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/tour.c");
    let told = run(&mut Command::new(build(&example, "tour", false)));
    println!("{told}");
    assert_eq!(told.lines().count(), 6);
}

#[cfg(feature = "gpu")]
#[test]
fn a_gpu_takes_part() {
    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/tour.c");
    let told = run(Command::new(build(&example, "tour_gpu", false)).arg("gpu"));
    assert!(told.starts_with("a GPU moves the bodies"), "{told}");
}

macro_rules! layouts {
    ($($name:ident { $($field:ident),+ })+) => {{
        use fidgets_c::*;
        let (mut program, mut expected) = (String::new(), String::new());
        $(
            let name = stringify!($name);
            writeln!(program, "printf(\"{name} %zu\\n\", sizeof({name}));").unwrap();
            writeln!(expected, "{name} {}", size_of::<$name>()).unwrap();
            // All fields: a new one has to be named here, too.
            let _ = |$name { $($field: _),+ }: $name| ();
            $(
                let field = stringify!($field);
                writeln!(program, "printf(\"{field} %zu %zu\\n\", offsetof({name}, {field}), sizeof((({name} *)0)->{field}));").unwrap();
                let size = |value: &$name| size_of_val(&value.$field);
                let bytes = std::mem::MaybeUninit::<$name>::zeroed();
                // Zeros are fine for all of these numbers, flags and pointers.
                let size = size(unsafe { bytes.assume_init_ref() });
                writeln!(expected, "{field} {} {size}", offset_of!($name, $field)).unwrap();
            )+
        )+
        (program, expected)
    }};
}

#[test]
fn both_sides_agree_on_every_struct() {
    let (program, expected) = layouts! {
        FidgetsPose { position, rotation }
        FidgetsQuat { x, y, z, w }
        FidgetsSettings {
            gravity, substeps, threads, can_sleep, sleep_speed, sleep_spin, sleep_delay,
            push_speed, bounce_speed
        }
        FidgetsBody {
            kind, home, pose, velocity, spin, damping, spin_damping, gravity_scale, mass,
            lock_movement, lock_turning, can_sleep, continuous, user_data
        }
        FidgetsBodyState { pose, velocity, spin, center_of_mass, mass, sleeping, user_data }
        FidgetsCollider {
            pose, density, friction, restitution, groups, mask, sensor, events, user_data
        }
        FidgetsJoint {
            kind, bodies, frames, has_limits, limits, has_motor, motor_speed, motor_strength,
            has_target, target, stiffness, damping, rest, ratio, collide, break_force,
            break_torque
        }
        FidgetsGrains { radius, density, friction }
        FidgetsSlime { spacing, density, shear, bulk, flow, damping, friction }
        FidgetsSoft {
            nodes, node_count, tetrahedra, tetrahedron_count, density, young, poisson, damping,
            radius, friction
        }
        FidgetsEvent {
            kind, colliders, bodies, point, normal, impulse, joint, force, torque
        }
        FidgetsFilter { groups, mask, sensors, without }
        FidgetsHit { collider, body, distance, point, normal }
        FidgetsCharacterSettings {
            half_length, radius, up, steepest, step_height, skin, mass, strength
        }
    };
    let header = include_str!("../include/fidgets.h");
    assert_eq!(header.matches("typedef struct {").count(), 1 + expected.matches("Fidgets").count());
    let program = format!(
        "#include \"fidgets.h\"\n#include <stdio.h>\nint main(void) {{\n{program}return 0;\n}}\n"
    );
    let source = folder().join("layouts.c");
    std::fs::write(&source, program).unwrap();
    assert_eq!(run(&mut Command::new(build(&source, "layouts", false))), expected);
}

/// Every function of the header is in the library, also for C++, and the
/// library has no others.
#[test]
fn the_header_and_the_library_have_the_same_functions() {
    let header = include_str!("../include/fidgets.h");
    let source = include_str!("../src/lib.rs");
    let is_name = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut declared: Vec<&str> = header
        .match_indices("fidgets_")
        .map(|(at, _)| header[at..].split(|c| !is_name(c)).next().unwrap())
        .filter(|name| header.contains(&format!("{name}(")) && *name != "fidgets_")
        .collect();
    let mut defined: Vec<&str> = source
        .match_indices("extern \"C\" fn ")
        .map(|(at, start)| source[at + start.len()..].split(|c| !is_name(c)).next().unwrap())
        .collect();
    declared.sort_unstable();
    declared.dedup();
    defined.sort_unstable();
    assert!(defined.len() > 50);
    assert_eq!(declared, defined);
    let table: String = declared.iter().map(|name| format!("(void *)&{name},\n")).collect();
    let program = format!(
        "#include \"fidgets.h\"\nstatic void *all[] = {{\n{table}}};\nint main() {{ return all[0] == nullptr; }}\n"
    );
    let source = folder().join("functions.cpp");
    std::fs::write(&source, program).unwrap();
    run(&mut Command::new(build(&source, "functions", true)));
}
