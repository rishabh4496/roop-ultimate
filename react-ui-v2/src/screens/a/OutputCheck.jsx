import React, { useState } from 'react';
import { Loader2, ShieldCheck } from 'lucide-react';
import { postJSON } from '@engine/api';
import { bytes, clock } from './format';

// What the file on disk is, read by the engine from the file itself: its header, its size, and whether its bytes still match the
// receipt signed when it was made. It says nothing about how the swap looks.
export const RECEIPT = {
  VERIFIED_TRUSTED_KEY_AND_CONTENT: ['ok', 'Unchanged since it was made here'],
  VERIFIED_UNTRUSTED_KEY_CONTENT: ['warn', 'Unchanged, but signed by a key this PC does not trust'],
  LEGACY_METADATA_ONLY: ['warn', 'Labelled, but not signed'],
  MISSING: ['warn', 'Unverified: it has no receipt'],
  CONTENT_MISMATCH: ['danger', 'Changed after it was made'],
  INVALID_SIGNATURE: ['danger', 'Its receipt is damaged or not genuine'],
  INCOMPLETE_TRANSACTION: ['danger', 'Unverified: signing did not finish'],
  UNSUPPORTED_CONTAINER: ['warn', 'Unverified: this file type cannot be checked'],
  UNVERIFIED_KEY: ['warn', 'Unverified: its signing key is not recognised'],
  VERIFIER_UNAVAILABLE: ['warn', 'Unverified: this PC cannot run the check'],
};
export const receiptOf = (status) => RECEIPT[status] || ['danger', 'Changed, or its receipt is not valid'];

export default function OutputCheck({ file }) {
  const [state, setState] = useState({ busy: false });
  const check = async () => {
    setState({ busy: true });
    try { setState({ busy: false, res: await postJSON('/api/provenance/verify', { file_path: file.absolute_path }, { timeout: 120000 }) }); }
    catch (e) { setState({ busy: false, error: e.message }); }
  };
  const { res, error, busy } = state;
  const [tone, text] = receiptOf(res?.status);
  const m = res?.media;
  const made = res?.manifest?.settings?.export;      // measured by decoding the whole file before it was signed
  const off = made?.timing?.max_error_ms;
  const rows = !res ? [] : [
    ['Video', m ? [m.codec, m.width && `${m.width} × ${m.height}`, m.fps && `${Number(m.fps).toFixed(2)} fps`].filter(Boolean).join(' · ') : 'the engine could not read it'],
    m && ['Length', `${m.duration_s ? clock(m.duration_s) : 'unknown'}${m.frames ? ` · ${m.frames.toLocaleString()} frames` : ''}`],
    m && file.kind === 'video' && ['Audio', m.audio_codec || 'none'],
    made?.kind === 'video' && ['Decoded when made', `${made.frames.toLocaleString()} frames${made.audio_rate ? ` · ${(made.audio_samples / made.audio_rate).toFixed(2)} s of sound` : ''}`],
    made?.kind === 'video' && off != null && ['Frame times', made.timing.against === 'source' ? (off < 1 ? 'same as the source' : `up to ${off.toFixed(0)} ms from the source`) : (off < 1 ? 'evenly spaced' : `up to ${off.toFixed(0)} ms from even`)],
    res.manifest?.size_bytes && ['Size when signed', bytes(res.manifest.size_bytes)],
    res.manifest?.sha256 && ['SHA-256 when signed', res.manifest.sha256],
  ].filter(Boolean);
  return (
    <section className="mt-3" aria-label="File check" data-testid="output-check">
      <button type="button" className="btn btn-sm" disabled={busy} onClick={check}>{busy ? <Loader2 size={13} className="animate-spin" /> : <ShieldCheck size={13} />} {res ? 'Check again' : 'Check this file'}</button>
      {error && <p className="mt-1.5 text-[12px] text-[var(--danger)]" role="alert">Could not check it: {error}</p>}
      {res && (
        <div className="mt-1.5" role="status">
          <p className="text-[12.5px] font-semibold" style={{ color: `var(--${tone})` }}>{text}</p>
          {tone === 'danger' && res.reason && <p className="mc-why">{res.reason}</p>}
          {made?.notes?.map((n) => <p key={n} className="mc-why">Note: {n}.</p>)}
          <dl className="mt-1 grid gap-1 text-[11.5px]">{rows.map(([k, v]) => <div key={k} className="flex justify-between gap-3"><dt className="shrink-0 text-[var(--fg-dim)]">{k}</dt><dd className="selectable min-w-0 break-all text-right text-[var(--fg)]">{v}</dd></div>)}</dl>
        </div>
      )}
    </section>
  );
}
