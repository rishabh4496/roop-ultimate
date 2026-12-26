/** Parse one JPEG from /api/target/preview_seq's 4-byte big-endian length stream. */
export function unpackPreviewFrame(buffer: ArrayBuffer): ArrayBuffer | null {
  if (buffer.byteLength === 0) return null;
  if (buffer.byteLength < 4) throw new Error('Preview frame response was truncated');
  const length = new DataView(buffer).getUint32(0, false);
  if (length === 0 || length + 4 > buffer.byteLength) throw new Error('Preview frame response had an invalid length');
  return buffer.slice(4, 4 + length);
}
