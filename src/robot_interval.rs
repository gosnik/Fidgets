use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    cpu::StepFailure,
    gpu::rigid_shader,
    robot::{allocate, bind_slots, upload, valid_vector, BODY_BYTES, CONTACT_BYTES},
    world::{bounded, lane},
    Error, GpuWorld,
};

const SHADER: &str = rigid_shader!(include_str!("robot_interval.wgsl"));
const WORKGROUP_SIZE: u32 = 64;
const HISTORY_BYTES: usize = 80;
const ACTIVITY_WORDS: usize = 8;
const STATE_WORDS: usize = 28;
const WAKE_WORD: usize = 7;
const COUNTS_WORD: usize = 20;
pub(crate) const REPORT_BYTES: u64 = 4 * STATE_WORDS as u64;
/// Finest retry is `dt / 2^8`, as in the C++ world.
pub(crate) const MAX_HALVINGS: u32 = 8;

/// When a connected group of bodies may fall asleep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sleeping {
    /// Every body of the group must stay below this speed in m/s.
    pub linear_velocity: f32,
    /// And below this rate in rad/s.
    pub angular_velocity: f32,
    /// For this many seconds.
    pub delay: f32,
}

impl Default for Sleeping {
    fn default() -> Self {
        Self {
            linear_velocity: 0.01,
            angular_velocity: 0.01,
            delay: 0.5,
        }
    }
}

/// Body counts after the last accepted interval of a sleeping world.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Activity {
    pub awake: u32,
    pub asleep: u32,
    /// Groups of dynamic bodies connected by joints or contacts.
    pub islands: u32,
}

/// How a world with step halving reached its last accepted interval.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StepReport {
    /// Attempts made for the last interval.
    pub attempts: u32,
    /// The accepted attempt used `2^subdivision_level` substeps.
    pub subdivision_level: u32,
    /// Rejected attempts since the world was created or reset.
    pub restarts: u32,
}

/// Why a world has not covered a step.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StepError {
    /// Even the smallest parts were rejected. What was accepted before stays, and
    /// the next step covers only the rest of this one.
    #[error("the step was rejected at its smallest size: {failure:?}")]
    Rejected { failure: StepFailure, report: StepReport },
    #[error(transparent)]
    World(#[from] Error),
}

/// An instantaneous change of momentum.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Impulse {
    /// World-space linear impulse in N·s.
    pub linear: [f32; 3],
    /// World-space angular impulse in N·m·s, besides the moment of `linear`.
    pub angular: [f32; 3],
    /// Where `linear` acts.
    pub point: ImpulsePoint,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImpulsePoint {
    /// Offset from the center of mass in body coordinates.
    Local([f32; 3]),
    World([f32; 3]),
}

impl Default for ImpulsePoint {
    fn default() -> Self {
        Self::Local([0.0; 3])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CommandRecord {
    ids: [u32; 4],
    linear: [f32; 4],
    point: [f32; 4],
    angular: [f32; 4],
}

const KINEMATIC: u32 = 0;
const LOCAL_POINT: u32 = 1;
const WORLD_POINT: u32 = 2;

fn valid_command(linear: [f32; 3], angular: [f32; 3]) -> bool {
    let limit = 2.0_f32.powi(20);
    bounded(linear, limit) && bounded(angular, limit)
}

pub(crate) struct IntervalPipelines {
    commands: wgpu::ComputePipeline,
    begin: wgpu::ComputePipeline,
    preflight: wgpu::ComputePipeline,
    retry: wgpu::ComputePipeline,
    restore: wgpu::ComputePipeline,
    substep: wgpu::ComputePipeline,
    end: wgpu::ComputePipeline,
    activity: [wgpu::ComputePipeline; 4],
    measure: wgpu::ComputePipeline,
    settle: wgpu::ComputePipeline,
}

impl IntervalPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fidgets interval stages"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            commands: pipeline("interval_commands"),
            begin: pipeline("interval_begin"),
            preflight: pipeline("interval_preflight"),
            retry: pipeline("interval_retry"),
            restore: pipeline("interval_restore"),
            substep: pipeline("interval_substep"),
            end: pipeline("interval_end"),
            activity: [
                pipeline("activity_reset"),
                pipeline("activity_union"),
                pipeline("activity_wake"),
                pipeline("activity_apply"),
            ],
            measure: pipeline("activity_measure"),
            settle: pipeline("activity_settle"),
        }
    }
}

pub(crate) struct Stage {
    pipeline: wgpu::ComputePipeline,
    groups: Vec<wgpu::BindGroup>,
    count: u32,
}

impl Stage {
    /// One workgroup of a pipeline with a single bind group.
    pub(crate) fn single(
        device: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
        slots: &[(u32, &wgpu::Buffer)],
    ) -> Self {
        let group = bind_slots(device, &pipeline.get_bind_group_layout(0), slots.iter().copied());
        Self { pipeline: pipeline.clone(), groups: vec![group], count: 1 }
    }

    pub(crate) fn run(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        for (index, group) in (0..).zip(&self.groups) {
            pass.set_bind_group(index, group, &[]);
        }
        pass.dispatch_workgroups(self.count, 1, 1);
    }
}

/// Buffers of the owning world that interval stages read or restore.
pub(crate) struct IntervalInputs<'a> {
    pub contacts: &'a wgpu::Buffer,
    pub graph: &'a wgpu::Buffer,
    pub joints: &'a wgpu::Buffer,
    pub trial_contacts: &'a wgpu::Buffer,
    pub colliders: &'a wgpu::Buffer,
    pub contact_records: u32,
    /// Last record of the averaged report, or zero.
    pub aggregate_record: u32,
    pub history_records: u32,
    pub history_word: usize,
    pub dirty_word: usize,
    pub body_count: u32,
    pub joint_count: u32,
    pub first_constraint: u32,
    /// Lanes of the trial pair count and of the accepted pair table, when the
    /// world lists its pairs anew every step.
    pub pair_lanes: Option<(u32, [u32; 2])>,
    pub edge_count: u32,
}

struct Substep {
    params: wgpu::Buffer,
    predict: wgpu::BindGroup,
    state: wgpu::BindGroup,
    preflight: Stage,
    apply: Stage,
}

/// Scheduled commands, retries and sleeping for one articulated world.
pub(crate) struct Interval {
    halvings: u32,
    sleeping: bool,
    state: wgpu::Buffer,
    commands_buffer: wgpu::Buffer,
    pending: Vec<CommandRecord>,
    // Steps of the submission being encoded that apply commands.
    commands_due: Vec<u32>,
    commands: Stage,
    begin: Stage,
    retry: Stage,
    restore: Stage,
    substep: Stage,
    end: Stage,
    activity: Vec<Stage>,
    settle: Vec<Stage>,
    /// Finer attempts. The undivided step uses the world's own settings.
    substeps: Vec<Substep>,
    first_preflight: Stage,
    first_apply: Stage,
}

/// The part of an [`Interval`] that outlives a rebuilt world.
pub(crate) struct CarriedInterval {
    pending: Vec<CommandRecord>,
    report: Vec<u8>,
}

impl Interval {
    pub(crate) fn carry(&self, report: &[u8]) -> CarriedInterval {
        CarriedInterval { pending: self.pending.clone(), report: report.to_vec() }
    }

    /// Take over commands for surviving bodies and the last step report.
    pub(crate) fn restore(
        &mut self,
        queue: &wgpu::Queue,
        carried: &CarriedInterval,
        bodies: &[Option<usize>],
    ) {
        self.pending = carried
            .pending
            .iter()
            .filter_map(|command| {
                let mut command = *command;
                command.ids[1] = bodies[command.ids[1] as usize]? as u32;
                Some(command)
            })
            .collect();
        for words in [4..7, COUNTS_WORD..COUNTS_WORD + 3] {
            let bytes = 4 * words.start..4 * words.end;
            queue.write_buffer(&self.state, bytes.start as u64, &carried.report[bytes]);
        }
    }

    pub(crate) fn new(
        device: &wgpu::Device,
        pipelines: &IntervalPipelines,
        state_layout: &wgpu::BindGroupLayout,
        base: &GpuWorld,
        halvings: u32,
        sleeping: Option<Sleeping>,
        inputs: &IntervalInputs<'_>,
    ) -> Result<Self, Error> {
        // Rejection without retries leaves the accepted contacts untouched.
        let (contact_records, history_records) = if halvings > 0 {
            (inputs.contact_records, inputs.history_records)
        } else {
            (0, 0)
        };
        let bodies = inputs.body_count.max(1);
        let policy = sleeping.unwrap_or_default();
        let mut words = vec![0u32; STATE_WORDS + ACTIVITY_WORDS * bodies as usize];
        words[8..16].copy_from_slice(&[
            contact_records,
            history_records,
            (inputs.history_word / 4) as u32,
            (inputs.dirty_word / 4) as u32,
            inputs.body_count,
            inputs.joint_count,
            inputs.first_constraint,
            inputs.pair_lanes.map_or(u32::MAX, |lanes| lanes.0),
        ]);
        words[16..19].copy_from_slice(
            &[
                policy.linear_velocity,
                policy.angular_velocity,
                policy.delay,
            ]
            .map(f32::to_bits),
        );
        words[COUNTS_WORD + 3] = if halvings > 0 {
            inputs.aggregate_record
        } else {
            0
        };
        let table = match inputs.pair_lanes {
            Some((_, table)) if halvings > 0 => table,
            _ => [0; 2],
        };
        words[24..26].copy_from_slice(&table);
        let checkpoint_bytes = u64::from(table[1]) * 16
            + u64::from(bodies) * BODY_BYTES as u64
            + u64::from(contact_records) * CONTACT_BYTES as u64
            + u64::from(history_records) * HISTORY_BYTES as u64;
        let limits = device.limits();
        if checkpoint_bytes > limits.max_buffer_size
            || checkpoint_bytes > u64::from(limits.max_storage_buffer_binding_size)
        {
            return Err(Error::DeviceLimits);
        }
        let state = upload(
            device,
            "Fidgets interval state",
            &words,
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        );
        let checkpoint = allocate(
            device,
            "Fidgets interval checkpoint",
            checkpoint_bytes,
            Usage::STORAGE,
        );
        let commands_buffer = upload(
            device,
            "Fidgets commands",
            &[CommandRecord::zeroed()],
            Usage::STORAGE,
        );
        let stage = |pipeline: &wgpu::ComputePipeline,
                     world: &[u32],
                     own: &[u32],
                     params: &wgpu::Buffer,
                     items: u32| {
            let world_buffer = |slot| match slot {
                0 => &base.bodies,
                1 => params,
                2 => &base.planes,
                3 => &base.candidates,
                _ => &base.status,
            };
            let own_buffer = |slot| match slot {
                0 => &state,
                1 => &commands_buffer,
                2 => &checkpoint,
                3 => inputs.contacts,
                4 => inputs.graph,
                5 => inputs.joints,
                6 => inputs.trial_contacts,
                _ => inputs.colliders,
            };
            Stage {
                pipeline: pipeline.clone(),
                groups: vec![
                    bind_slots(
                        device,
                        &pipeline.get_bind_group_layout(0),
                        world.iter().map(|&slot| (slot, world_buffer(slot))),
                    ),
                    bind_slots(
                        device,
                        &pipeline.get_bind_group_layout(1),
                        own.iter().map(|&slot| (slot, own_buffer(slot))),
                    ),
                ],
                count: items.max(1).div_ceil(WORKGROUP_SIZE),
            }
        };
        let params = &base.params;
        let copied = bodies.max(contact_records).max(history_records).max(table[1]);
        let edges = inputs.edge_count.max(bodies);
        let [reset, union, wake, apply] = &pipelines.activity;
        let substeps = (1..=halvings)
            .map(|level| {
                let params = upload(
                    device,
                    "Fidgets substep settings",
                    &[base.substep_params(substep_dt(base, level))],
                    Usage::UNIFORM | Usage::COPY_DST,
                );
                Substep {
                    predict: base.substep_bind_group(&params),
                    state: bind_slots(
                        device,
                        state_layout,
                        [
                            (0, &base.bodies),
                            (1, &params),
                            (3, &base.candidates),
                            (4, &base.status),
                        ],
                    ),
                    preflight: stage(&pipelines.preflight, &[0, 1, 4], &[0], &params, bodies),
                    apply: stage(apply, &[0, 1, 2, 3, 4], &[0, 4], &params, bodies),
                    params,
                }
            })
            .collect();
        Ok(Self {
            halvings,
            sleeping: sleeping.is_some(),
            commands: stage(&pipelines.commands, &[0, 4], &[1], params, 1),
            begin: stage(&pipelines.begin, &[0, 4], &[0, 2, 3, 4], params, copied),
            retry: stage(&pipelines.retry, &[4], &[0], params, 1),
            restore: stage(&pipelines.restore, &[0, 4], &[0, 2, 3, 4], params, copied),
            substep: stage(&pipelines.substep, &[4], &[0, 3], params, 1),
            end: stage(&pipelines.end, &[4], &[0], params, 1),
            activity: vec![
                stage(reset, &[4], &[0], params, bodies),
                stage(union, &[0, 4], &[0, 4, 5, 6, 7], params, edges),
                stage(wake, &[0, 4], &[0, 4, 5, 6, 7], params, edges),
            ],
            first_apply: stage(apply, &[0, 1, 2, 3, 4], &[0, 4], params, bodies),
            settle: vec![
                stage(&pipelines.measure, &[0, 4], &[0], params, bodies),
                stage(&pipelines.settle, &[0, 1, 4], &[0], params, bodies),
            ],
            first_preflight: stage(&pipelines.preflight, &[0, 1, 4], &[0], params, bodies),
            substeps,
            state,
            commands_buffer,
            pending: Vec::new(),
            commands_due: Vec::new(),
        })
    }

    pub(crate) fn sleeping(&self) -> bool {
        self.sleeping
    }

    /// Whether every step needs these stages, with or without commands.
    pub(crate) fn always(&self) -> bool {
        self.sleeping || self.halvings > 0
    }

    pub(crate) fn has_commands(&self, steps: Range<u32>) -> bool {
        self.pending
            .iter()
            .any(|command| steps.contains(&command.ids[0]))
    }

    pub(crate) fn wake(&self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.state, 4 * WAKE_WORD as u64, bytemuck::bytes_of(&1u32));
    }

    pub(crate) fn update_settings(&self, queue: &wgpu::Queue, base: &GpuWorld) {
        for (substep, level) in self.substeps.iter().zip(1..) {
            let params = base.substep_params(substep_dt(base, level));
            queue.write_buffer(&substep.params, 0, bytemuck::bytes_of(&params));
        }
    }

    pub(crate) fn reset(&mut self, queue: &wgpu::Queue) {
        self.pending.clear();
        queue.write_buffer(&self.state, 0, &[0; 32]);
        let first = 4 * COUNTS_WORD as u64;
        queue.write_buffer(&self.state, first, &[0; 12]);
        let activity = 4 * STATE_WORDS as u64;
        queue.write_buffer(
            &self.state,
            activity,
            &vec![0; (self.state.size() - activity) as usize],
        );
    }

    pub(crate) fn push_impulse(
        &mut self,
        step: u32,
        body: usize,
        impulse: Impulse,
    ) -> Result<(), Error> {
        let (kind, point) = match impulse.point {
            ImpulsePoint::Local(point) => (LOCAL_POINT, point),
            ImpulsePoint::World(point) => (WORLD_POINT, point),
        };
        if !valid_command(impulse.linear, impulse.angular) || !valid_vector(point) {
            return Err(Error::InvalidBody(body));
        }
        self.insert(CommandRecord {
            ids: [step, body as u32, kind, 0],
            linear: lane(impulse.linear, 0.0),
            point: lane(point, 0.0),
            angular: lane(impulse.angular, 0.0),
        });
        Ok(())
    }

    pub(crate) fn push_kinematic(
        &mut self,
        step: u32,
        body: usize,
        linear: [f32; 3],
        angular: [f32; 3],
    ) -> Result<(), Error> {
        if !valid_command(linear, angular) {
            return Err(Error::InvalidBody(body));
        }
        self.insert(CommandRecord {
            ids: [step, body as u32, KINEMATIC, 0],
            linear: lane(linear, 0.0),
            point: [0.0; 4],
            angular: lane(angular, 0.0),
        });
        Ok(())
    }

    /// Keep commands in step order, prescribed velocities first, and otherwise
    /// in the order they were given.
    fn insert(&mut self, command: CommandRecord) {
        let key = |command: &CommandRecord| (command.ids[0], command.ids[2] != KINEMATIC);
        let at = self
            .pending
            .partition_point(|other| key(other) <= key(&command));
        self.pending.insert(at, command);
    }

    /// Upload the commands of a range of steps before its intervals are encoded.
    pub(crate) fn upload_commands(&mut self, device: &wgpu::Device, steps: Range<u32>) {
        let end = self
            .pending
            .partition_point(|command| command.ids[0] < steps.end);
        let due: Vec<_> = self.pending.drain(..end).collect();
        self.commands_due = due.iter().map(|command| command.ids[0]).collect();
        if due.is_empty() {
            return;
        }
        // Every submission gets fresh storage, so several can be in flight.
        self.commands_buffer = upload(device, "Fidgets commands", &due, Usage::STORAGE);
        self.commands.groups[1] = bind_slots(
            device,
            &self.commands.pipeline.get_bind_group_layout(1),
            [(1, &self.commands_buffer)],
        );
    }

    pub(crate) fn needed(&self, step: u32) -> bool {
        self.always() || self.commands_due.contains(&step)
    }

    pub(crate) fn state(&self) -> &wgpu::Buffer {
        &self.state
    }

    pub(crate) fn unpack_report(bytes: &[u8]) -> (StepReport, Activity) {
        let words: &[u32] = &bytes
            .chunks_exact(4)
            .map(bytemuck::pod_read_unaligned)
            .collect::<Vec<u32>>();
        let report = StepReport {
            attempts: words[4],
            subdivision_level: words[6],
            restarts: words[5],
        };
        let activity = Activity {
            awake: words[COUNTS_WORD],
            asleep: words[COUNTS_WORD + 1],
            islands: words[COUNTS_WORD + 2],
        };
        (report, activity)
    }

    /// Encode one interval. `step` records a full simulation step with the
    /// prediction and state bindings it is given.
    pub(crate) fn encode(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        step: u32,
        base: (&wgpu::BindGroup, &wgpu::BindGroup),
        mut substep: impl FnMut(
            &mut wgpu::ComputePass<'_>,
            &wgpu::BindGroup,
            &wgpu::BindGroup,
            &[&Stage],
        ),
    ) {
        let commanded = self.commands_due.contains(&step);
        let guarded = commanded || self.halvings > 0;
        if guarded {
            self.begin.run(pass);
        }
        for level in 0..=self.halvings {
            let finer = level
                .checked_sub(1)
                .map(|index| &self.substeps[index as usize]);
            if level > 0 {
                self.retry.run(pass);
                self.restore.run(pass);
            }
            if commanded {
                self.commands.run(pass);
            }
            if level < self.halvings {
                finer
                    .map_or(&self.first_preflight, |finer| &finer.preflight)
                    .run(pass);
            }
            let (predict, state) = finer.map_or(base, |finer| (&finer.predict, &finer.state));
            let mut activity = Vec::new();
            if self.sleeping {
                activity.extend(&self.activity);
                activity.push(finer.map_or(&self.first_apply, |finer| &finer.apply));
            }
            for index in 0..1u32 << level {
                substep(pass, predict, state, &activity);
                if index + 1 < 1 << level {
                    self.substep.run(pass);
                }
            }
        }
        if guarded {
            self.end.run(pass);
            self.restore.run(pass);
        }
        if self.sleeping {
            for stage in &self.settle {
                stage.run(pass);
            }
        }
    }
}

fn substep_dt(base: &GpuWorld, level: u32) -> f32 {
    base.settings().dt / (1u32 << level) as f32
}
