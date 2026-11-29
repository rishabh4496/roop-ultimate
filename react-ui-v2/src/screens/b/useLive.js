import { useCallback, useEffect, useRef, useState } from 'react';
import { getJSON, postJSON } from '@engine/api';
import { notify } from '../../ui/controls';
import { readPref, writePref, clamp } from './prefs';

// The live camera, as the ENGINE reports it (docs/LIVE_MODE.md, app/routes_livecam.py, roop/virtualcam.py).
//   GET  /api/livecam/status         { active, error, stats{...}, source_type, ... } or { active: false }
//   POST /api/livecam/start|stop     the session lives in the engine; the camera opens in its capture thread
//   GET  /api/livecam/sources        monitors and windows the engine can capture instead of a webcam
//   GET  /api/livecam/audio/devices  the sounddevice list (empty without sounddevice)
// `active` here is only ever the engine's own answer: a capture thread that died (camera read failed,
// desktop capture failed) clears it and leaves `error`, which this hook surfaces instead of a stale "live".

export const RESOLUTIONS = ['640x480', '1280x720', '1920x1080'];
export const SOURCE_KINDS = [['webcam', 'Webcam'], ['monitor', 'Screen'], ['window', 'Window']];
const DEFAULTS = { cam: 0, res: '1280x720', fps: 30, interval: 6, obs: false, audio: false, source: 'webcam', mirror: false };
const HISTORY = 120;

const int = (v, lo, hi, fb) => (Number.isFinite(Number(v)) ? clamp(Math.round(Number(v)), lo, hi) : fb);

function loadForm() {
  const raw = readPref('live.form', {}, (v) => v !== null && typeof v === 'object');
  return {
    cam: int(raw.cam, 0, 9, DEFAULTS.cam),
    res: RESOLUTIONS.includes(raw.res) ? raw.res : DEFAULTS.res,
    fps: int(raw.fps, 10, 60, DEFAULTS.fps),
    interval: int(raw.interval, 1, 30, DEFAULTS.interval),
    obs: raw.obs === true,
    audio: raw.audio === true,
    source: SOURCE_KINDS.some(([k]) => k === raw.source) ? raw.source : DEFAULTS.source,
    mirror: raw.mirror === true,
  };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);

export default function useLive() {
  const [form, setFormState] = useState(loadForm);
  const [status, setStatus] = useState(null);
  const [online, setOnline] = useState(null);
  const [pending, setPending] = useState(''); // 'start' | 'stop' | ''
  const [startError, setStartError] = useState('');
  const [samples, setSamples] = useState([]);
  const [devices, setDevices] = useState({ audio: [], audioError: '', monitors: [], windows: [], sourcesOk: null });
  const [audioIn, setAudioIn] = useState('');
  const [audioOut, setAudioOut] = useState('');
  const [target, setTarget] = useState('');
  const alive = useRef(true);
  const activeRef = useRef(false);

  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);

  const setForm = useCallback((patch) => setFormState((f) => { const next = { ...f, ...patch }; writePref('live.form', next); return next; }), []);

  const ingest = useCallback((st) => {
    setStatus(st);
    setOnline(true);
    activeRef.current = !!st?.active;
    const stats = st?.stats;
    if (st?.active && stats) {
      setSamples((s) => [...s, { t: Date.now(), fps: num(stats.processing_fps), lat: num(stats.last_latency_ms), avg: num(stats.average_latency_ms) }].slice(-HISTORY));
    }
  }, []);

  // Status poll: 2/s while a session is up (it carries the numbers), every 4 s otherwise so a session started
  // from another window, or one the engine ended, shows up.
  useEffect(() => {
    let timer;
    let stop = false;
    const tick = async () => {
      if (!document.hidden) {
        try { const st = await getJSON('/api/livecam/status', { timeout: 4000 }); if (!stop) ingest(st); } catch { if (!stop) setOnline(false); }
      }
      if (!stop) timer = setTimeout(tick, activeRef.current ? 500 : 4000);
    };
    tick();
    return () => { stop = true; clearTimeout(timer); };
  }, [ingest]);

  const loadDevices = useCallback(async () => {
    const [audio, src] = await Promise.allSettled([getJSON('/api/livecam/audio/devices'), getJSON('/api/livecam/sources', { timeout: 20000 })]);
    if (!alive.current) return;
    setDevices({
      audio: audio.status === 'fulfilled' && Array.isArray(audio.value?.devices) ? audio.value.devices : [],
      audioError: audio.status === 'fulfilled' ? audio.value?.error || '' : 'audio devices unavailable',
      monitors: src.status === 'fulfilled' && Array.isArray(src.value?.monitors) ? src.value.monitors : [],
      windows: src.status === 'fulfilled' && Array.isArray(src.value?.windows) ? src.value.windows : [],
      sourcesOk: src.status === 'fulfilled',
    });
  }, []);
  useEffect(() => { loadDevices(); }, [loadDevices]);

  const start = useCallback(async () => {
    setPending('start'); setStartError(''); setSamples([]);
    try {
      const body = {
        cam_number: form.cam,
        resolution: form.res,
        fps: form.fps,
        detector_interval: form.interval,
        stream_obs: form.obs,
        audio_input_device: form.audio ? (audioIn || null) : null,
        audio_output_device: form.audio ? (audioOut || null) : null,
        source_type: form.source,
      };
      if (form.source !== 'webcam') body.target_id = target || null;
      await postJSON('/api/livecam/start', body, { timeout: 0 });
      // 200 only means the session was created: the device opens in the engine's capture thread. Ask until it
      // reports itself active, or says why it is not.
      let st = null;
      for (let waited = 0; waited < 10000 && alive.current; waited += 400) {
        await sleep(400);
        st = await getJSON('/api/livecam/status', { timeout: 4000 }).catch(() => null);
        if (st) ingest(st);
        if (st?.active || st?.error) break;
      }
      if (!alive.current) return;
      if (st?.active) notify(`Live ${form.source === 'webcam' ? `camera ${form.cam}` : form.source} running${form.obs ? ' → streaming to the virtual camera' : ''}`);
      else {
        const why = st?.error || (form.source === 'webcam' ? `Camera ${form.cam} could not be opened: check the index and close other apps using it` : `The ${form.source} could not be captured`);
        setStartError(why); notify(why, 'error');
      }
    } catch (e) { setStartError(e.message); notify(e.message, 'error'); } finally { if (alive.current) setPending(''); }
  }, [form, audioIn, audioOut, target, ingest]);

  const stop = useCallback(async () => {
    setPending('stop');
    try { await postJSON('/api/livecam/stop', {}); } catch (e) { notify(e.message, 'error'); }
    try { ingest(await getJSON('/api/livecam/status', { timeout: 4000 })); } catch { /* the next poll reports it */ }
    if (alive.current) { setPending(''); notify('Live camera stopped', 'info'); }
  }, [ingest]);

  const active = !!status?.active;
  const frames = num(status?.stats?.frames) || 0;
  // starting: asked, or the engine is up but has delivered no frame yet. live: it has. The engine ended it: error set, not active.
  const phase = pending === 'start' ? 'starting' : pending === 'stop' ? 'stopping' : active ? (frames > 0 ? 'live' : 'warming') : status?.error ? 'failed' : 'idle';
  return { form, setForm, status, online, phase, active, pending, startError, samples, devices, loadDevices, audioIn, setAudioIn, audioOut, setAudioOut, target, setTarget, start, stop };
}
