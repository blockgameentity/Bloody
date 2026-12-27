/**
 * Real-time lock-free AudioWorkletProcessor hosting `/wasm/blood_requiem_seq.wasm`
 * (compiled from `site/wasm/requiem_seq.blood` via `blood-0.0.2 --target wasm32-unknown-unknown --cdylib`,
 * zero `unsafe`, zero host imports, zero heap allocations per 128-frame audio quantum).
 */

const WORKLET_NAME = "blood-requiem-seq";
const MAX_WASM_CHUNK = 256;
const EVENT_STRIDE = 16;
const METER_POST_INTERVAL = 6; // ~16 ms (62.5 Hz) at 48 kHz / 128 frames

class BloodRequiemSeqProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.ready = false;
    this.stopped = false;
    this.releasing = false;
    this.blockCounter = 0;

    const opts = (options && options.processorOptions) || {};
    const sr = typeof sampleRate === "number" && sampleRate > 0 ? sampleRate : opts.sampleRate || 48000;

    try {
      const mod =
        opts.wasmModule instanceof WebAssembly.Module
          ? opts.wasmModule
          : new WebAssembly.Module(opts.wasmBytes);
      const instance = new WebAssembly.Instance(mod, {});
      const W = instance.exports;
      if (typeof W.__wasm_call_ctors === "function") W.__wasm_call_ctors();

      W.blood_seq_init(sr);
      if (typeof W.blood_alloc === "function" && typeof W.blood_free === "function") {
        const reserve = W.blood_alloc(1 << 19, 16);
        if (reserve) W.blood_free(reserve, 1 << 19);
      }

      this.wasm = W;
      this.outLPtr = W.blood_seq_out_l_ptr() >>> 0;
      this.outRPtr = W.blood_seq_out_r_ptr() >>> 0;
      this.metersPtr = W.blood_seq_meters_ptr() >>> 0;
      this.eventsPtr = W.blood_seq_events_ptr() >>> 0;
      this.statePtr = W.blood_seq_state_ptr() >>> 0;
      this.bindViews();
      this.ready = true;

      if (typeof W.blood_seq_set_variant === "function") {
        W.blood_seq_set_variant(opts.variantId | 0);
      }
      if (opts.autoStart) {
        W.blood_seq_start(opts.trackId | 0, opts.phaseId | 0);
      }
    } catch (err) {
      this.stopped = true;
      this.port.postMessage({
        type: "error",
        message: err && err.message ? String(err.message) : "Failed to initialize blood_requiem_seq.wasm",
      });
    }

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (!msg || !this.ready || this.stopped) return;
      const W = this.wasm;
      switch (msg.type) {
        case "setVariant":
          if (typeof W.blood_seq_set_variant === "function") {
            W.blood_seq_set_variant(msg.variantId | 0);
          }
          break;
        case "start":
          this.releasing = false;
          if (typeof W.blood_seq_set_variant === "function" && msg.variantId !== undefined) {
            W.blood_seq_set_variant(msg.variantId | 0);
          }
          W.blood_seq_start(msg.trackId | 0, msg.phaseId | 0);
          break;
        case "jump":
          this.releasing = false;
          W.blood_seq_jump(msg.phaseId | 0);
          break;
        case "stepLead":
          W.blood_seq_step_lead();
          break;
        case "release":
          this.releasing = true;
          W.blood_seq_release();
          break;
        case "stop":
          W.blood_seq_stop();
          this.stopped = true;
          break;
      }
    };
  }

  bindViews() {
    const buf = this.wasm.memory.buffer;
    this.memBuf = buf;
    this.outLView = new Float32Array(buf, this.outLPtr, MAX_WASM_CHUNK);
    this.outRView = new Float32Array(buf, this.outRPtr, MAX_WASM_CHUNK);
    this.metersView = new Float32Array(buf, this.metersPtr, 16);
    this.eventsView = new Float32Array(buf, this.eventsPtr, EVENT_STRIDE * 8);
    this.stateView = new Int32Array(buf, this.statePtr, 16);
  }

  snapshotMeters() {
    const m = this.metersView;
    return [
      m[0], m[1], m[2], m[3], m[4], m[5],
      m[6], m[7], m[8], m[9], m[10], m[11],
      m[12],
    ];
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return !this.stopped;
    const chL = out[0];
    const chR = out.length > 1 ? out[1] : null;
    const totalFrames = chL.length;

    if (!this.ready || this.stopped) {
      chL.fill(0);
      if (chR) chR.fill(0);
      return false;
    }

    const W = this.wasm;
    let offset = 0;
    let batchedEvents = null;

    while (offset < totalFrames) {
      const chunk = Math.min(MAX_WASM_CHUNK, totalFrames - offset);
      const evCount = W.blood_seq_render(chunk) | 0;
      if (this.memBuf !== W.memory.buffer) this.bindViews();

      for (let i = 0; i < chunk; i++) {
        chL[offset + i] = this.outLView[i];
      }
      if (chR) {
        for (let i = 0; i < chunk; i++) {
          chR[offset + i] = this.outRView[i];
        }
      }

      if (evCount > 0) {
        if (!batchedEvents) batchedEvents = [];
        const ev = this.eventsView;
        for (let e = 0; e < evCount; e++) {
          const b = e * EVENT_STRIDE;
          batchedEvents.push(
            ev[b + 0],
            ev[b + 1],
            ev[b + 2],
            ev[b + 3],
            ev[b + 4],
            ev[b + 5],
            ev[b + 6],
            ev[b + 7],
            ev[b + 8],
            ev[b + 9],
            ev[b + 10],
            ev[b + 11],
          );
        }
      }
      offset += chunk;
    }

    this.blockCounter++;
    if (batchedEvents) {
      this.port.postMessage({
        type: "events",
        ev: batchedEvents,
        m: this.snapshotMeters(),
      });
    } else if (this.blockCounter % METER_POST_INTERVAL === 0) {
      this.port.postMessage({
        type: "meters",
        m: this.snapshotMeters(),
      });
    }

    if (this.releasing && this.stateView[1] === 0 && this.stateView[0] === 0) {
      this.releasing = false;
      this.stopped = true;
      this.port.postMessage({ type: "released" });
      return false;
    }

    return true;
  }
}

registerProcessor(WORKLET_NAME, BloodRequiemSeqProcessor);