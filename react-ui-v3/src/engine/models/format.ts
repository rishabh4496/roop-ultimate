// Formatters shared by the screens. Times from the engine are epoch SECONDS (floats).

const pad = (n: number) => String(n).padStart(2, '0');

export const bytes = (n: number | string | null | undefined): string => {
  const v = Number(n) || 0;
  if (v >= 1073741824) return `${(v / 1073741824).toFixed(2)} GB`;
  if (v >= 1048576) return `${(v / 1048576).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(v / 1024))} KB`;
};

/** m:ss (or h:mm:ss) for a media position or an ETA; a dash for unknown. */
export const clock = (s: number | null | undefined): string => {
  if (s == null || !Number.isFinite(s) || s < 0) return '–';
  const t = Math.round(s);
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  return h ? `${h}:${pad(m)}:${pad(t % 60)}` : `${m}:${pad(t % 60)}`;
};

/** "2h 5m" / "3m 12s" / "41s" for how long something took. */
export const dur = (s: number | null | undefined): string => {
  if (s == null || !Number.isFinite(s)) return '—';
  if (s >= 3600) return `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`;
  if (s >= 60) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  return `${Math.round(s)}s`;
};

export const when = (t: number | string | null | undefined): string => {
  if (!t) return '';
  const d = typeof t === 'number' ? new Date(t * (t < 1e12 ? 1000 : 1)) : new Date(t);
  return Number.isNaN(d.getTime()) ? String(t) : d.toLocaleString();
};

export const ago = (t: number | null | undefined): string => {
  if (!t) return '';
  const s = Math.max(0, Date.now() / 1000 - t);
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
};

export const baseName = (p: string | null | undefined): string => String(p || '').split(/[\\/]/).pop() || '';

export const isVideoFile = (f: { kind?: string; name?: string } | null | undefined): boolean => f?.kind === 'video' || /\.(mp4|mkv|webm|avi|mov|m4v)$/i.test(f?.name || '');

/** Saves text as a file through a temporary link (CSV / JSON exports). */
export function downloadText(name: string, text: string, type: string): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
