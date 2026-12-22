//! Reads what worlds show without waiting for the GPU, as browsers require.

use std::{collections::VecDeque, sync::mpsc};

use wgpu::BufferUsages as Usage;

use crate::{
    cpu::{GrainId, GrainState, MpmPoint, StepFailure},
    gpu::GpuContext,
    robot::allocate,
    CordSnapshot, CordWorld, CoupledWorld, Error, SoftNodeState, SoftWorld,
};

/// Copies that may be under way at once. One per frame hides their latency.
const IN_FLIGHT: usize = 3;

pub(crate) mod sealed {
    use super::*;

    pub trait Source {
        type View;
        fn context(&self) -> &GpuContext;
        fn ranges(&self) -> Vec<(&wgpu::Buffer, u64, u64)>;
        fn unpack(&self, parts: &[&[u8]]) -> Self::View;
    }
}

/// A world that a [`Viewer`] can read.
pub trait Viewable: sealed::Source {}
impl<T: sealed::Source> Viewable for T {}

struct Copy {
    staging: wgpu::Buffer,
    sizes: Vec<u64>,
    done: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// Follows one world. Unlike the snapshots of the worlds it never blocks, so
/// its views lag behind by a frame or two.
#[derive(Default)]
pub struct Viewer {
    copies: VecDeque<Copy>,
}

impl Viewer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Ask for the state after everything submitted so far, and return the
    /// newest state that has arrived since the last call. Call this once per
    /// frame, always with the same world.
    pub fn poll<W: Viewable>(&mut self, world: &W) -> Result<Option<W::View>, Error> {
        let context = world.context();
        let _ = context.device.poll(wgpu::PollType::Poll);
        let mut view = None;
        while let Some(copy) = self.copies.front() {
            match copy.done.try_recv() {
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return Err(Error::ReadbackDisconnected),
                Ok(result) => result?,
            }
            let Some(copy) = self.copies.pop_front() else { break };
            let mapped = copy.staging.slice(..).get_mapped_range()?;
            let mut rest = &mapped[..];
            let mut parts = Vec::new();
            for size in copy.sizes {
                let (part, tail) = rest.split_at(size as usize);
                parts.push(part);
                rest = tail;
            }
            view = Some(world.unpack(&parts));
        }
        if self.copies.len() < IN_FLIGHT {
            self.copies.push_back(request(context, &world.ranges()));
        }
        Ok(view)
    }
}

fn request(context: &GpuContext, ranges: &[(&wgpu::Buffer, u64, u64)]) -> Copy {
    let device = &context.device;
    let sizes: Vec<_> = ranges.iter().map(|range| range.2).collect();
    let size = sizes.iter().sum();
    let staging = allocate(device, "Fidgets view", size, Usage::MAP_READ | Usage::COPY_DST);
    let mut commands = device.create_command_encoder(&Default::default());
    let mut to = 0;
    for &(buffer, from, size) in ranges.iter().filter(|range| range.2 > 0) {
        commands.copy_buffer_to_buffer(buffer, from, &staging, to, size);
        to += size;
    }
    context.queue.submit([commands.finish()]);
    let (send, done) = mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = send.send(result);
    });
    Copy { staging, sizes, done }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyPose {
    pub position: [f32; 3],
    pub orientation: [f32; 4],
}

/// What a [`CoupledWorld`] shows. After a rejection it holds the last accepted
/// state.
#[derive(Clone, Debug)]
pub struct CoupledView {
    /// In the order of the scene.
    pub bodies: Vec<BodyPose>,
    pub soft: Vec<Vec<SoftNodeState>>,
    pub grains: Vec<(GrainId, GrainState)>,
    pub material: Vec<MpmPoint>,
    pub completed_steps: u32,
    /// Why the world stopped, until it resumes.
    pub failure: Option<StepFailure>,
}

impl sealed::Source for CoupledWorld {
    type View = CoupledView;

    fn context(&self) -> &GpuContext {
        self.gpu()
    }

    fn ranges(&self) -> Vec<(&wgpu::Buffer, u64, u64)> {
        self.view_ranges()
    }

    fn unpack(&self, parts: &[&[u8]]) -> CoupledView {
        self.unpack_view(parts)
    }
}

impl sealed::Source for SoftWorld {
    type View = Vec<SoftNodeState>;

    fn context(&self) -> &GpuContext {
        self.gpu()
    }

    fn ranges(&self) -> Vec<(&wgpu::Buffer, u64, u64)> {
        vec![(self.accepted_buffer(), 0, self.accepted_buffer().size())]
    }

    fn unpack(&self, parts: &[&[u8]]) -> Vec<SoftNodeState> {
        crate::soft::unpack_nodes(parts[0])
    }
}

impl sealed::Source for CordWorld {
    type View = CordSnapshot;

    fn context(&self) -> &GpuContext {
        self.gpu()
    }

    fn ranges(&self) -> Vec<(&wgpu::Buffer, u64, u64)> {
        self.state_ranges()
    }

    fn unpack(&self, parts: &[&[u8]]) -> CordSnapshot {
        crate::cord::unpack(parts[0], parts[1])
    }
}
