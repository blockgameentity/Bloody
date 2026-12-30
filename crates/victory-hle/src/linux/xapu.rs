//! The console's audio decoder (`xapu.dll`) on a host that is not Windows:
//! Opus packets in, float PCM out.
//!
//! The console hands a title one connection for one kind of processing, a
//! block of memory for its packets and output, a queue of commands, and one
//! result per command. Every command is decoded when it is queued — this host
//! has no audio DSP to schedule against, and a decode of one Opus packet is
//! microseconds — so results come back in the order the commands went in.
//!
//! The `ConnectInput`, `ConnectOutput`, `CommandId` and `ApuResult` layouts are
//! the console's, byte for byte: the title reads them, and a field moved is a
//! title reading a length as a pointer.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use parking_lot::Mutex;
use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;

use opus_pure::OpusDecoder;

use crate::{HleModule, hle_export};

/// `S_OK`.
const S_OK: i32 = 0;
/// `E_INVALIDARG`.
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
/// `E_OUTOFMEMORY`.
const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
/// `E_NOTIMPL`: a processing kind this host does not decode.
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
/// The decoder's own busy answers, as the console's header numbers them.
const QUEUE_FULL: i32 = 0x8AC8_1000u32 as i32;
const PENDING_RESULTS: i32 = 0x8AC8_1001u32 as i32;
const INVALID_COMMAND: i32 = 0x8AC8_1002u32 as i32;
const INVALID_STREAM: i32 = 0x8AC8_1003u32 as i32;
const ALREADY_ACTIVE: i32 = 0x8AC8_1005u32 as i32;
const BAD_PACKET: i32 = 0x8AC8_1008u32 as i32;

/// The only processing kind: plain Opus decoding.
const DECODE_OPUS: u32 = 1;
/// Command kinds.
const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;
/// `CommandId::options`: signal the connection's event when a result is ready.
const SIGNAL: u32 = 1;
/// `ConnectInput::options`: deinterleaved output, and a result event.
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;
/// The longest Opus packet at 48 kHz: 120 ms.
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: usize,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: i32,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    event: usize,
    options: u32,
    per_stream: u32,
    state: Mutex<State>,
}

struct State {
    streams: Vec<Option<OpusDecoder>>,
    queued: Vec<u32>,
    results: VecDeque<ApuResult>,
    /// Reusable PCM decode scratch buffer (avoids a 46 KiB heap alloc + zero-fill per packet).
    pcm: Vec<f32>,
    commands: u32,
    dequeued: u32,
}

fn lock(connection: &Connection) -> parking_lot::MutexGuard<'_, State> {
    connection.state.lock()
}

/// `XApuConnect`: the memory, the event, and a decoder slot per stream.
pub unsafe extern "win64" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> i32 {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title's own structures.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: an auto-reset event, no name, from this runtime's own table.
        let event = crate::linux::w32_synch::CreateEventW(std::ptr::null_mut(), 0, 0, std::ptr::null());
        if event == 0 {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        0
    };
    let streams = input.streams as usize;
    let connection = Box::new(Connection {
        memory,
        layout,
        event,
        options: input.options,
        per_stream: input.commands_per_stream,
        state: Mutex::new(State {
            streams: (0..streams).map(|_| None).collect(),
            queued: vec![0; streams],
            results: VecDeque::with_capacity(streams.min(64)),
            pcm: Vec::new(),
            commands: 0,
            dequeued: 0,
        }),
    });
    let boxed = Box::into_raw(connection);
    // SAFETY: the title's own out-parameters.
    unsafe {
        (*output).memory = memory.cast();
        (*output).result_event = event;
        handle.write_unaligned(boxed);
    }
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        "audio decoder connected"
    );
    S_OK
}

/// `XApuDisconnect`: the memory, the event and the decoders.
pub unsafe extern "win64" fn XApuDisconnect(handle: *mut Connection) -> i32 {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    if connection.event != 0 {
        // SAFETY: this runtime's own event table.
        crate::linux::w32_synch::CloseHandle(connection.event);
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

/// `XApuEnqueueCommand`: the command runs now, its result is queued.
pub unsafe extern "win64" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> i32 {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let mut state = lock(connection);
    let stream = id.stream as usize;
    if stream >= state.streams.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let mut result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let State {
        streams, pcm, ..
    } = &mut *state;
    let decoder = &mut streams[stream];
    match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this structure.
            let channels = unsafe { command.cast::<Activate>().read_unaligned() }.channels;
            result.error = if decoder.is_some() {
                ALREADY_ACTIVE
            } else if !(1..=2).contains(&channels) {
                E_INVALIDARG
            } else {
                match OpusDecoder::new(48_000, channels as usize) {
                    Ok(made) => {
                        *decoder = Some(made);
                        S_OK
                    }
                    Err(_) => E_INVALIDARG,
                }
            };
        }
        DEACTIVATE => *decoder = None,
        RESET => {
            if let Some(active) = decoder {
                let _ = active.reset_state();
            }
        }
        NOTIFY => {}
        PROCESS => {
            // SAFETY: a process command is this structure.
            let asked = unsafe { command.cast::<Process>().read_unaligned() };
            match decoder {
                Some(active) => process(active, connection.options, &asked, pcm, &mut result),
                None => result.error = INVALID_STREAM,
            }
        }
        _ => return INVALID_COMMAND,
    }
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    state.results.push_back(result);
    if !total.is_null() {
        // SAFETY: an optional out-parameter.
        unsafe { total.write_unaligned(state.commands) };
    }
    drop(state);
    if id.options & SIGNAL != 0 && connection.event != 0 {
        // SAFETY: this runtime's own event.
        crate::linux::w32_synch::SetEvent(connection.event);
    }
    S_OK
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    decoder: &mut OpusDecoder,
    options: u32,
    command: &Process,
    pcm: &mut Vec<f32>,
    result: &mut ApuResult,
) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet, in its own connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let needed = MAX_FRAMES * channels;
    if pcm.len() < needed {
        pcm.resize(needed, 0.0);
    }
    let decoded = match decoder.decode(packet, MAX_FRAMES, &mut pcm[..needed]) {
        Ok(frames) => frames,
        Err(_) => {
            result.error = BAD_PACKET;
            return;
        }
    };
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &pcm[first * channels..(first + frames) * channels];
    let bytes = frames * channels * 4;
    if bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes` of the
        // `output_length` the title promised; writing bytes avoids requiring
        // a four-byte alignment of the title's own pointer.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            let (left, right) = out.split_at_mut(frames * 4);
            if victory_blood::audio_dsp_v3::enabled() {
                victory_blood::audio_dsp_v3::f32_deinterleave_bytes(kept, left, right);
            } else {
                let (left, _) = left.as_chunks_mut::<4>();
                let (right, _) = right.as_chunks_mut::<4>();
                for (index, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                    left[index] = frame[0].to_le_bytes();
                    right[index] = frame[1].to_le_bytes();
                }
            }
        } else {
            #[cfg(target_endian = "little")]
            unsafe {
                // SAFETY: `kept` is `frames * channels` little-endian `f32`s (`bytes` bytes),
                // non-overlapping with guest `output`.
                std::ptr::copy_nonoverlapping(kept.as_ptr().cast::<u8>(), output, bytes);
            }
            #[cfg(not(target_endian = "little"))]
            for (at, sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *at = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

/// `XApuDequeueResult`: the oldest result, in the order the commands came.
pub unsafe extern "win64" fn XApuDequeueResult(
    handle: *mut Connection,
    out: *mut ApuResult,
) -> i32 {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &*handle });
    let Some(result) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

/// `XApuGetResultCount`: how many results are waiting.
pub unsafe extern "win64" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &*handle });
    if !total.is_null() {
        // SAFETY: an optional out-parameter.
        unsafe { total.write_unaligned(state.dequeued) };
    }
    state.results.len() as u32
}

/// The module: the console's own Opus decoder.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A connection with no event and one stream, and its memory back.
    #[test]
    fn a_connection_opens_and_closes() {
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 1,
            commands_per_stream: 2,
            memory: 4096,
            frames_per_output: 0,
            options: 0,
        };
        // SAFETY: plain structures, and room for the handle.
        let mut output: ConnectOutput = unsafe { std::mem::zeroed() };
        let mut handle: *mut Connection = std::ptr::null_mut();
        // SAFETY: as above.
        let answer = unsafe { XApuConnect(&input, &mut output, &mut handle) };
        assert_eq!(answer, S_OK);
        assert!(!output.memory.is_null());
        // SAFETY: the connection this call made.
        assert_eq!(unsafe { XApuDisconnect(handle) }, S_OK);
    }

    /// A processing kind that is not Opus decoding is refused, and nothing is
    /// handed over.
    #[test]
    fn another_processing_kind_is_not_implemented() {
        let input = ConnectInput {
            process: 9,
            streams: 1,
            commands_per_stream: 1,
            memory: 64,
            frames_per_output: 0,
            options: 0,
        };
        // SAFETY: plain structures.
        let mut output: ConnectOutput = unsafe { std::mem::zeroed() };
        let mut handle: *mut Connection = std::ptr::null_mut();
        // SAFETY: as above.
        assert_eq!(
            unsafe { XApuConnect(&input, &mut output, &mut handle) },
            E_NOTIMPL
        );
    }

    #[test]
    fn process_reuses_pcm_scratch_buffer_across_multiple_packets() {
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 1,
            commands_per_stream: 4,
            memory: 4096,
            frames_per_output: 0,
            options: 0,
        };
        let mut output: ConnectOutput = unsafe { std::mem::zeroed() };
        let mut handle: *mut Connection = std::ptr::null_mut();
        assert_eq!(unsafe { XApuConnect(&input, &mut output, &mut handle) }, S_OK);

        let activate = Activate {
            id: CommandId { kind: ACTIVATE, stream: 0, sequence: 1, options: 0, context: 0 },
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            unsafe { XApuEnqueueCommand(handle, &raw const activate.id, std::ptr::null_mut()) },
            S_OK
        );
        let mut res: ApuResult = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { XApuDequeueResult(handle, &mut res) }, S_OK);
        let act_err = res.error;
        assert_eq!(act_err, S_OK);

        // Minimal valid 20ms stereo Opus silence TOC packet (`0xfc 0xff 0xfe`).
        let packet = [0xfcu8, 0xff, 0xfe];
        let mut pcm_out = vec![0u8; 960 * 2 * 4];
        let mut first_pcm_ptr = 0usize;
        for seq in 2..=5u32 {
            let cmd = Process {
                id: CommandId { kind: PROCESS, stream: 0, sequence: seq, options: 0, context: 0 },
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 960,
                input_length: packet.len() as u32,
                input: packet.as_ptr(),
                output_length: pcm_out.len() as u32,
                output: pcm_out.as_mut_ptr(),
            };
            assert_eq!(
                unsafe { XApuEnqueueCommand(handle, &raw const cmd.id, std::ptr::null_mut()) },
                S_OK
            );
            assert_eq!(unsafe { XApuDequeueResult(handle, &mut res) }, S_OK);
            let err = res.error;
            let frames = res.frames;
            assert_eq!(err, S_OK);
            assert!(frames > 0);
            let ptr = lock(unsafe { &*handle }).pcm.as_ptr() as usize;
            if first_pcm_ptr == 0 {
                first_pcm_ptr = ptr;
            } else {
                assert_eq!(ptr, first_pcm_ptr, "reused pcm scratch buffer without realloc");
            }
        }
        assert_eq!(unsafe { XApuDisconnect(handle) }, S_OK);
    }
}
