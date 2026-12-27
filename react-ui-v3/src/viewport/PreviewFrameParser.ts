/** The JPEGs in /api/target/preview_seq's stream: a 4-byte big-endian length before each. */
export function unpackPreviewFrames(buffer: ArrayBuffer): ArrayBuffer[] {
  const view = new DataView(buffer);
  const frames: ArrayBuffer[] = [];
  for (let at = 0; at < buffer.byteLength;) {
    if (at + 4 > buffer.byteLength) throw new Error('Preview frame response was truncated');
    const length = view.getUint32(at, false);
    if (length === 0 || at + 4 + length > buffer.byteLength) throw new Error('Preview frame response had an invalid length');
    frames.push(buffer.slice(at + 4, at + 4 + length));
    at += 4 + length;
  }
  return frames;
}
