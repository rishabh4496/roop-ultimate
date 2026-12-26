// Text and records people paste into a bug report: no folders, no file names, no keys. File names go too, because clips and
// facesets are often named after a person.
const MEDIA = 'mp4|mov|mkv|webm|avi|m4v|gif|png|jpe?g|webp|bmp|tiff?|wav|mp3|m4a|flac|fsz3d|fsz|roop|cube|json|csv|txt|log';
// shortcut: a bare file name containing spaces keeps the words before its last one unless the caller passes it in `names`; quote
// names in the engine's log to close that. A folder without an extension takes the rest of its line with it: its end is unknowable.
const RULES: Array<[RegExp, string]> = [
  [/(token|key|secret|password|authorization)(["']?\s*[=:]\s*)(?:(?:bearer|basic)\s+)?\S+/gi, '$1$2<hidden>'],
  [/(?:\b[a-z]:[\\/]|\\\\)(?:[^\\/:*?"<>|\r\n]+[\\/])*(?:[^\\/:*?"<>|\r\n]*?\.[a-z0-9]{1,6}\b|[^\\/:*?"<>|\r\n]*)/gi, '<path>'],
  [/(^|[\s"'(=])\/(?:home|Users|mnt|media|root|tmp|var|opt|srv|data|workspace)\/(?:[^/"'<>|\r\n]+\/)*(?:[^/"'<>|\r\n]*?\.[a-z0-9]{1,6}\b|[^/"'<>|\r\n]*)/gi, '$1<path>'],
  [/[\w.+-]+@[\w-]+\.[\w.]+/g, '<address>'],
  [new RegExp(`[^\\s"'()\\\\/<>:]+\\.(${MEDIA})\\b`, 'gi'), '<file>.$1'],
];

export const redact = (text: unknown, names: ReadonlyArray<string | null | undefined> = []): string => RULES.reduce((s, [re, to]) => s.replace(re, to),
  names.reduce<string>((s, name) => (name ? s.replaceAll(name, '<file>') : s), String(text ?? '')));

/** The same for every string inside a record. */
export function redactAll<T>(value: T): T;
export function redactAll(value: unknown): unknown {
  if (typeof value === 'string') return redact(value);
  if (Array.isArray(value)) return value.map((v: unknown) => redactAll(v));
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, redactAll(v)]));
  return value;
}
