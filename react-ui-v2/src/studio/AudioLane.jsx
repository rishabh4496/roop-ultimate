import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { getJSON } from '@engine/api';

// The timeline's audio rows (React UI 1.0's waveform: useAudioTrackWave / the filmstrip envelope).
//   GET /api/target/waveform?media_id=&bins=   the clip's own audio; the engine builds the envelope once per file
//                                               in the background, so the first answers are {ready:false} - ask again.
//   GET /api/audio/waveform?path=&bins=        an uploaded dub track (the Audio panel's "Replace audio").
// Peaks are 0-255 on a square-root scale, base64. Both rows share the clip's time axis: a dub longer than the
// clip runs off the end, a shorter one stops early - which is the point of showing it.

export function decodePeaks(b64) {
  if (!b64) return new Uint8Array(0);
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function useWaveform(url, { retries = 40, delayMs = 1500 } = {}) {
  const [state, setState] = useState({ status: url ? 'loading' : 'idle', peaks: null, duration: 0 });
  useEffect(() => {
    if (!url) { setState({ status: 'idle', peaks: null, duration: 0 }); return undefined; }
    setState({ status: 'loading', peaks: null, duration: 0 });
    let alive = true;
    let timer = null;
    let tries = 0;
    const attempt = async () => {
      try {
        const r = await getJSON(url, { timeout: 10000 });
        if (!alive) return;
        if (r.state === 'none') { setState({ status: 'none', peaks: null, duration: 0 }); return; }
        if (!r.ready) {
          if (++tries > retries) { setState({ status: 'error', peaks: null, duration: 0 }); return; }
          setState((s) => ({ ...s, status: 'building' }));
          timer = setTimeout(attempt, delayMs);
          return;
        }
        setState({ status: 'ready', peaks: decodePeaks(r.peaks), duration: Number(r.duration) || 0 });
      } catch {
        if (alive) setState({ status: 'error', peaks: null, duration: 0 });
      }
    };
    attempt();
    return () => { alive = false; clearTimeout(timer); };
  }, [url, retries, delayMs]);
  return state;
}

/** Mirrored envelope; `span` is the share of the lane the peaks cover (dub vs clip length). */
function Wave({ peaks, span = 1, color, label }) {
  const canvas = useRef(null);
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    const el = canvas.current?.parentElement;
    if (!el) return undefined;
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const c = canvas.current;
    if (!c || !w || !peaks?.length) return;
    const dpr = window.devicePixelRatio || 1;
    const H = 26;
    c.width = Math.round(w * dpr); c.height = Math.round(H * dpr);
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, H);
    ctx.fillStyle = color;
    const drawW = Math.min(w, w * span);
    const mid = H / 2;
    for (let x = 0; x < drawW; x++) {
      const a = Math.floor((x / drawW) * peaks.length);
      const b = Math.max(a + 1, Math.floor(((x + 1) / drawW) * peaks.length));
      let m = 0;
      for (let k = a; k < b && k < peaks.length; k++) if (peaks[k] > m) m = peaks[k];
      const h = Math.max(0.5, (m / 255) * (H / 2 - 1));
      ctx.fillRect(x, mid - h, 1, h * 2);
    }
  }, [peaks, w, span, color]);
  return <canvas ref={canvas} className="tl-wave" role="img" aria-label={label} style={{ width: '100%', height: 26 }} />;
}

const WORD = { loading: 'reading audio…', building: 'building the waveform…', none: 'no audio track', error: 'waveform unavailable' };

export default function AudioLanes({ mediaId, clipSeconds, dubPath }) {
  const clip = useWaveform(mediaId ? `/api/target/waveform?media_id=${encodeURIComponent(mediaId)}&bins=2048` : '');
  const dub = useWaveform(dubPath ? `/api/audio/waveform?path=${encodeURIComponent(dubPath)}&bins=2048` : '');
  const clipLen = clipSeconds > 0 ? clipSeconds : clip.duration;
  return (
    <div className="mt-2 space-y-1" aria-label="Audio" data-testid="audio-lanes">
      <div className="flex items-center gap-2">
        <span className="w-24 shrink-0 text-[11px] font-medium text-[#7dd3fc]">{dubPath ? 'Clip audio' : 'Audio'}</span>
        <div className="tl-lane tl-wave-lane flex-1" data-testid="audio-lane-clip" data-status={clip.status}>
          {clip.status === 'ready' ? <Wave peaks={clip.peaks} color={dubPath ? 'rgba(125,211,252,.35)' : 'rgba(125,211,252,.8)'} label={`Clip audio waveform, ${clip.duration.toFixed(1)} s${dubPath ? ' (replaced by the dub in the render)' : ''}`} />
            : <span className="tl-wave-note">{WORD[clip.status] || ''}</span>}
        </div>
      </div>
      {dubPath && (
        <div className="flex items-center gap-2">
          <span className="w-24 shrink-0 text-[11px] font-medium text-[#fb923c]">Dub</span>
          <div className="tl-lane tl-wave-lane flex-1" data-testid="audio-lane-dub" data-status={dub.status}>
            {dub.status === 'ready'
              ? <Wave peaks={dub.peaks} span={clipLen > 0 ? dub.duration / clipLen : 1} color="rgba(251,146,60,.85)" label={`Dub track waveform, ${dub.duration.toFixed(1)} s against a ${clipLen.toFixed(1)} s clip`} />
              : <span className="tl-wave-note">{WORD[dub.status] || ''}</span>}
          </div>
          {dub.status === 'ready' && clipLen > 0 && Math.abs(dub.duration - clipLen) > 0.25 && (
            <span className="shrink-0 font-mono text-[10.5px] text-[var(--warn)]" data-testid="audio-dub-delta" title="The dub and the clip differ in length">
              {dub.duration > clipLen ? '+' : '−'}{Math.abs(dub.duration - clipLen).toFixed(1)} s
            </span>
          )}
        </div>
      )}
    </div>
  );
}
