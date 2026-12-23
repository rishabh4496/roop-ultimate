import { useCallback, useEffect, useRef, useState } from 'react';
import { getJSON, postJSON } from '@engine/api';
import { notify } from '../../ui/controls';
import { useStudio } from '../../engine/studio';
import { buildPreviewPayload } from '../../engine/payload';
import { consentScope, confirmAuthorization } from '../../engine/consent';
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

export function liveConsentScope(form, target, studio) {
  const capture = form.source === 'webcam'
    ? `webcam device ${form.cam}`
    : `${form.source} ${target || '(no target selected)'}`;
  const payload = buildPreviewPayload(studio, { frame: studio.frame || 1, swap: true });
  payload.target_media_id = `live:${form.source}:${form.source === 'webcam' ? form.cam : target || 'unselected'}`;
  const scoped = consentScope({ target_name: `Live capture: ${capture}`, payload }, studio);
  return `${scoped}\nOperation: process this capture in real time${form.obs ? ' and optionally send it to the OBS virtual camera' : ''}.`;
}

/** The UI's existing prompt may pass an explicit true; direct hook callers must confirm here. */
export async function requestLiveCameraStart({ form, target, audioIn, audioOut, studio, consentAttested = false }) {
  if (consentAttested !== true && !await confirmAuthorization('starting live face swapping', [liveConsentScope(form, target, studio)])) {
    return { cancelled: true };
  }
  const body = {
    cam_number: form.cam,
    resolution: form.res,
    fps: form.fps,
    detector_interval: form.interval,
    stream_obs: form.obs,
    audio_input_device: form.audio && audioIn !== '' ? Number(audioIn) : null,
    audio_output_device: form.audio && audioOut !== '' ? Number(audioOut) : null,
    source_type: form.source,
    consent_attested: true,
  };
  if (form.source !== 'webcam') body.target_id = target || null;
  return { cancelled: false, response: await postJSON('/api/livecam/start', body, { timeout: 0 }) };
}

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
  const action = useRef(null);
  const statusEpoch = useRef(0);

  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);

  const setForm = useCallback((patch) => setFormState((f) => { const next = { ...f, ...patch }; writePref('live.form', next); return next; }), []);

  const ingest = useCallback((st) => {
    const wasActive = activeRef.current;
    const active = st?.active === true;
    setStatus(st);
    setOnline(true);
    activeRef.current = active;
    const stats = st?.stats;
    if (active && stats) {
      const sample = { t: Date.now(), fps: num(stats.processing_fps), lat: num(stats.last_latency_ms), avg: num(stats.average_latency_ms) };
      setSamples((s) => wasActive ? [...s, sample].slice(-HISTORY) : [sample]);
    }
    if (active) setStartError('');
  }, []);

  // Status poll: 2/s while a session is up (it carries the numbers), every 4 s otherwise so a session started
  // from another window, or one the engine ended, shows up.
  useEffect(() => {
    let timer;
    let stop = false;
    const tick = async () => {
      if (!document.hidden && !action.current) {
        const epoch = statusEpoch.current;
        try {
          const st = await getJSON('/api/livecam/status', { timeout: 4000 });
          if (!stop && epoch === statusEpoch.current) ingest(st);
        } catch {
          if (!stop && epoch === statusEpoch.current) setOnline(false);
        }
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

  const begin = useCallback((kind) => {
    if (action.current) return false;
    action.current = kind;
    statusEpoch.current += 1;
    setPending(kind);
    return true;
  }, []);
  const end = useCallback(() => {
    action.current = null;
    if (alive.current) setPending('');
  }, []);

  const start = useCallback(async (consentAttested = false) => {
    if (!begin('start')) return;
    setStartError('');
    try {
      const startResult = await requestLiveCameraStart({
        form, target, audioIn, audioOut, studio: useStudio.getState(), consentAttested,
      });
      if (startResult.cancelled) {
        const why = 'Live camera authorization cancelled.';
        setStartError(why); notify(why, 'warn');
        return;
      }
      // 200 only means the session was created: the device opens in the engine's capture thread. Ask until it
      // reports itself active, or says why it is not.
      let st = null;
      const deadline = Date.now() + 10000;
      while (alive.current && Date.now() < deadline) {
        st = await getJSON('/api/livecam/status', { timeout: Math.max(1, Math.min(4000, deadline - Date.now())) }).catch(() => null);
        if (!alive.current) return;
        if (st) ingest(st); else setOnline(false);
        if (st?.active || st?.error) break;
        await sleep(400);
      }
      if (!alive.current) return;
      if (!st?.active) {
        const why = st?.error || (st ? 'The engine did not start the live session' : 'Could not verify that the live session started');
        setStartError(why); notify(why, 'error');
      }
    } catch (e) {
      if (alive.current) { setStartError(e.message); notify(e.message, 'error'); }
    } finally { end(); }
  }, [form, audioIn, audioOut, target, ingest, begin, end]);

  const stop = useCallback(async () => {
    if (!begin('stop')) return;
    try {
      await postJSON('/api/livecam/stop', {});
      let st;
      try { st = await getJSON('/api/livecam/status', { timeout: 4000 }); }
      catch {
        if (alive.current) setOnline(false);
        throw new Error('Could not verify that the live session stopped');
      }
      if (!alive.current) return;
      ingest(st);
      if (st?.active === false && !st.error) notify('Live camera stopped', 'info');
      else notify(st?.error || 'The engine still reports a live session', 'error');
    } catch (e) {
      if (alive.current) notify(e.message, 'error');
    } finally { end(); }
  }, [ingest, begin, end]);

  const active = status?.active === true;
  const frames = num(status?.stats?.frames) || 0;
  // starting: asked, or the engine is up but has delivered no frame yet. live: it has. The engine ended it: error set, not active.
  const phase = pending === 'start' ? 'starting' : pending === 'stop' ? 'stopping' : online !== true ? 'unknown' : active ? (frames > 0 ? 'live' : 'warming') : status?.error ? 'failed' : 'idle';
  return { form, setForm, status, online, phase, active, pending, startError, samples, devices, loadDevices, audioIn, setAudioIn, audioOut, setAudioOut, target, setTarget, start, stop };
}
