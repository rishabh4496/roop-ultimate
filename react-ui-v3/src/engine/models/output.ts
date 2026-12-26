// The render deck's output naming, as pure functions.
//
// output_template is expanded by the engine (app/roop/template_parser.py, utilities.replace_template):
// {file} the target's name without extension, {i} the file index, {date} YYYY-MM-DD, {time} HH-MM-SS,
// {timestamp} Unix seconds. Unknown {tokens} are left as typed; the extension comes from the output
// format (video) or the image format (still). This mirrors that so the deck can show the file that
// will be written; it never decides the name itself.
export const TEMPLATE_TOKENS = ['{file}', '{i}', '{date}', '{time}', '{timestamp}'];
const BAD_CHARS = /[<>:"/\\|?*]/;
const pad = (n: number) => String(n).padStart(2, '0');

/** The file name the engine would write for `template`, a target called `targetName`, and `ext` (no dot). */
export function previewName(template: string, targetName: string | null | undefined, ext: string, now = new Date(), index = 0): string {
  const file = String(targetName || 'target').replace(/\.[^./\\]+$/, '');
  const values: Record<string, string> = {
    file, i: String(index),
    date: `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`,
    time: `${pad(now.getHours())}-${pad(now.getMinutes())}-${pad(now.getSeconds())}`,
    timestamp: String(Math.floor(now.getTime() / 1000)),
  };
  const stem = String(template).replace(/\{([^}]+)\}/g, (whole: string, key: string) => (Object.prototype.hasOwnProperty.call(values, key) ? values[key]! : whole));
  return `${stem}.${ext}`;
}

/** Why `template` cannot be a file name, or null. The engine would write it as typed, so refuse what the OS refuses. */
export function templateProblem(template: unknown): string | null {
  const t = String(template ?? '');
  if (!t.trim()) return 'A name is needed: an empty template would name the file by its extension alone';
  if (BAD_CHARS.test(t.replace(/\{[^}]*\}/g, '')) || Array.from(t).some((c) => c.charCodeAt(0) < 32)) return 'A file name cannot contain / \\ : * ? " < > |';
  if (t.length > 120) return 'Keep the name under 120 characters';
  return null;
}
