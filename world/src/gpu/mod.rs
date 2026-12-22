//! Worlds that are computed on a GPU.

mod guide;
mod hull;
mod joint;
mod matter;
mod readback;
mod solve;
mod world;

pub(crate) use guide::{Echo, Haunting, Interest, MEMORY, News};
pub(crate) use joint::JointLive;
pub use matter::PointReading;
#[cfg(test)]
pub(crate) use solve::{Point, Row};
pub use world::{
    Capacity, GpuBody, GpuContact, GpuEvent, GpuJoint, GpuStatus, GpuWorld, JointReading,
    Pipelines, State,
};
pub(crate) use world::{Report, Role};

use crate::Error;

/// Open the fastest GPU, without a window. For games that draw, use the device
/// that draws instead.
pub async fn request_device() -> Result<(wgpu::Device, wgpu::Queue), Error> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    // The worlds bound the sizes that they dispatch, and checking each of them
    // again takes longer than most of the work.
    descriptor.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    let instance = wgpu::Instance::new(descriptor.with_env());
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    };
    let adapter = instance.request_adapter(&options).await.map_err(|_| Error::NoGpu)?;
    let most = adapter.limits();
    let descriptor = wgpu::DeviceDescriptor {
        label: Some("Fidgets"),
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: most.max_storage_buffer_binding_size,
            max_buffer_size: most.max_buffer_size,
            ..Default::default()
        },
        ..Default::default()
    };
    adapter.request_device(&descriptor).await.map_err(|_| Error::NoGpu)
}
