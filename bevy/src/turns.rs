//! Lets a window change its size in peace.
//!
//! The surface of a window can only be configured while the GPU has nothing to
//! do, and wgpu gives up when it gets work meanwhile. Bevy does that on its
//! render thread, while the next step of a physics on the GPU may already send
//! work from the main thread. So the main thread waits for the window first.
//!
//! It holds nothing while it waits, or the two could wait for each other.

use crate::Physics;
use bevy::{
    ecs::system::NonSendMarker,
    prelude::*,
    render::{Extract, ExtractSchedule, Render, RenderApp, view::window::prepare_windows},
    window::PresentMode,
};
use std::{
    sync::{Arc, Condvar, Mutex, PoisonError},
    time::Duration,
};

/// A render thread that stopped never gets there, and nobody shall hang for
/// that.
const PATIENCE: Duration = Duration::from_secs(1);
/// Frames after a change in which Bevy may configure the surface once more.
const LATER: u32 = 10;

/// Whether the render thread still has to look after its windows.
#[derive(Resource, Clone, Default)]
struct Busy(Arc<(Mutex<bool>, Condvar)>);

impl Busy {
    fn set(&self, busy: bool) {
        *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) = busy;
        self.0.1.notify_all();
    }

    /// Whether it got ready in time.
    fn wait(&self, patience: Duration) -> bool {
        let busy = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
        let wait = self.0.1.wait_timeout_while(busy, patience, |busy| *busy);
        let (mut busy, wait) = wait.unwrap_or_else(PoisonError::into_inner);
        *busy = false;
        !wait.timed_out()
    }
}

pub(crate) fn build(app: &mut App) {
    // There the surfaces belong to the main thread, so that nothing else runs
    // on it meanwhile.
    if cfg!(any(target_os = "macos", target_os = "ios", target_family = "wasm")) {
        return;
    }
    let busy = Busy::default();
    let Some(render) = app.get_sub_app_mut(RenderApp) else { return };
    render
        .insert_resource(busy.clone())
        .add_systems(ExtractSchedule, look)
        .add_systems(Render, (|busy: Res<Busy>| busy.set(false)).after(prepare_windows));
    app.insert_resource(busy).add_systems(First, wait);
}

/// While both threads meet, and before either goes on.
fn look(
    busy: Res<Busy>,
    windows: Extract<Query<(Entity, &Window)>>,
    mut last: Local<Vec<(Entity, UVec2, PresentMode)>>,
    mut left: Local<u32>,
) {
    let each =
        |(entity, window): (Entity, &Window)| (entity, window.physical_size(), window.present_mode);
    let now: Vec<_> = windows.iter().map(each).collect();
    *left = if *last == now { left.saturating_sub(1) } else { LATER };
    *last = now;
    busy.set(*left > 0);
}

/// On the main thread, as the render thread needs all the others.
fn wait(_main: NonSendMarker, busy: Res<Busy>, physics: Res<Physics>) {
    if physics.world().gpu().is_some() && !busy.wait(PATIENCE) {
        debug!("the windows weren't ready in time");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_waits_until_the_windows_are_ready_but_not_forever() {
        let busy = Busy::default();
        assert!(busy.wait(PATIENCE));
        busy.set(true);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                busy.set(false);
            });
            assert!(busy.wait(10 * PATIENCE));
        });
        busy.set(true);
        assert!(!busy.wait(Duration::from_millis(5)));
        // And then no longer.
        assert!(busy.wait(PATIENCE));
    }
}
