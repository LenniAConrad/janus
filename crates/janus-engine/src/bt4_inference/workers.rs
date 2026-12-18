//! One scoped CPU team for a BT4 forward pass. Each stage temporarily lends
//! its input buffers to the team by moving their Vecs into shared storage.
//! A helper owns its output until it returns the chunk to the caller.

use super::kernels::{attention_head_range, project_smolgen_heads};
use super::weights::Dense;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{PoisonError, RwLock};
use std::thread;

#[derive(Clone, Copy)]
pub(super) enum Kernel<'weights> {
    Dense(&'weights Dense, usize),
    Smolgen(&'weights [f32], usize),
    Attention(usize),
}

impl Kernel<'_> {
    fn run(self, [input, key, value, bias]: [&[f32]; 4], output: &mut [f32], first: usize) {
        match self {
            Self::Dense(layer, tokens) => layer.forward_features(input, tokens, output, first),
            Self::Smolgen(shared, per_head) => {
                project_smolgen_heads(shared, input, output, first, per_head);
            }
            Self::Attention(depth) => {
                attention_head_range(input, key, value, bias, output, first, depth);
            }
        }
    }
}

/// Only the caller mutates the stage, between batches. Helpers read it
/// concurrently and drop the read guard before returning their output.
#[derive(Default)]
struct Stage<'weights> {
    inputs: [Vec<f32>; 4],
    kernel: Option<Kernel<'weights>>,
}

impl Stage<'_> {
    fn slices(&self) -> [&[f32]; 4] {
        std::array::from_fn(|index| self.inputs[index].as_slice())
    }

    fn swap_inputs(&mut self, inputs: &mut [&mut Vec<f32>]) {
        for (slot, input) in self.inputs.iter_mut().zip(inputs) {
            std::mem::swap(slot, *input);
        }
    }
}

struct Chunk {
    first: usize,
    len: usize,
    scratch: Vec<f32>,
}

struct Worker {
    start: SyncSender<Chunk>,
    complete: Receiver<Vec<f32>>,
    scratch: Vec<f32>,
}

pub(super) struct Team<'scope, 'weights> {
    stage: &'scope RwLock<Stage<'weights>>,
    helpers: Vec<Worker>,
}

/// Runs the forward pass on the caller and up to `threads - 1` helpers.
/// If the OS refuses a helper, later stages use the smaller team.
pub(super) fn with_team<'weights, T>(
    threads: usize,
    run: impl FnOnce(&mut Team<'_, 'weights>) -> T,
) -> T {
    let stage = RwLock::new(Stage::default());
    let mut helpers = Vec::new();
    if threads <= 1 || helpers.try_reserve_exact(threads - 1).is_err() {
        return run(&mut Team {
            stage: &stage,
            helpers,
        });
    }
    thread::scope(|scope| {
        let stage = &stage;
        for _ in 1..threads {
            let (start, commands) = sync_channel::<Chunk>(1);
            // Each channel only ever holds one message. In an unwind, neither
            // endpoint needs its peer to receive before it can drop the channel.
            let (done, complete) = sync_channel(1);
            if thread::Builder::new()
                .name("janus-bt4-worker".into())
                .spawn_scoped(scope, move || {
                    while let Ok(Chunk {
                        first,
                        len,
                        mut scratch,
                    }) = commands.recv()
                    {
                        if scratch
                            .try_reserve_exact(len.saturating_sub(scratch.len()))
                            .is_ok()
                        {
                            scratch.resize(len, 0.0);
                            let stage = stage.read().unwrap_or_else(PoisonError::into_inner);
                            let Some(kernel) = stage.kernel else { break };
                            kernel.run(stage.slices(), &mut scratch, first);
                        } else {
                            scratch.clear();
                        }
                        if done.send(scratch).is_err() {
                            break;
                        }
                    }
                })
                .is_ok()
            {
                helpers.push(Worker {
                    start,
                    complete,
                    scratch: Vec::new(),
                });
            }
        }
        run(&mut Team { stage, helpers })
    })
}

impl<'weights> Team<'_, 'weights> {
    /// Partitions output into whole units. Each helper reuses its own scratch.
    /// A refused reservation leaves an empty result for the caller to compute.
    pub(super) fn run(
        &mut self,
        kernel: Kernel<'weights>,
        inputs: &mut [&mut Vec<f32>],
        output: &mut [f32],
        unit: usize,
        parallel: bool,
    ) {
        let units = output.len() / unit;
        let workers = units.min(self.helpers.len() + 1);
        if !parallel || workers <= 1 {
            let mut slices = [&[][..]; 4];
            for (slot, input) in slices.iter_mut().zip(inputs) {
                *slot = input;
            }
            kernel.run(slices, output, 0);
            return;
        }

        {
            let mut stage = self.stage.write().unwrap_or_else(PoisonError::into_inner);
            stage.swap_inputs(inputs);
            stage.kernel = Some(kernel);
        }
        let units_per_worker = units.div_ceil(workers);
        let chunk_len = units_per_worker * unit;
        let (caller_output, rest) = output.split_at_mut(chunk_len);
        for (index, (worker, chunk)) in self
            .helpers
            .iter_mut()
            .zip(rest.chunks(chunk_len))
            .enumerate()
        {
            let _ = worker.start.send(Chunk {
                first: (index + 1) * units_per_worker,
                len: chunk.len(),
                scratch: std::mem::take(&mut worker.scratch),
            });
        }

        {
            let stage = self.stage.read().unwrap_or_else(PoisonError::into_inner);
            kernel.run(stage.slices(), caller_output, 0);
            for (index, (worker, chunk)) in self
                .helpers
                .iter_mut()
                .zip(rest.chunks_mut(chunk_len))
                .enumerate()
            {
                worker.scratch = worker.complete.recv().unwrap_or_default();
                if worker.scratch.len() == chunk.len() {
                    chunk.copy_from_slice(&worker.scratch);
                } else {
                    kernel.run(stage.slices(), chunk, (index + 1) * units_per_worker);
                }
            }
        }
        let mut stage = self.stage.write().unwrap_or_else(PoisonError::into_inner);
        stage.swap_inputs(inputs);
        stage.kernel = None;
    }
}
