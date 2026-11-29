// Reads a saved faceset (.fsz) in the browser to show its member faces and their quality scores.
// An .fsz is a ZIP: root-level 0.png, 1.png, ... (the reference crops) and, from FaceSet V2 on, a
// metadata.json whose `sources[]` carry each crop's `reference_member`, `quality.score` and pose
// (app/roop/faceset_v2.py). The file is fetched through /api/file, which serves the faceset library.
// Only the central directory, STORED and DEFLATE entries are handled - all the engine writes.

const EOCD = 0x06054b50;
const CENTRAL = 0x02014b50;

function parseZip(buffer) {
  const dv = new DataView(buffer);
  const u8 = new Uint8Array(buffer);
  let eocd = -1;
  for (let i = buffer.byteLength - 22; i >= Math.max(0, buffer.byteLength - 65557); i -= 1) {
    if (dv.getUint32(i, true) === EOCD) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error('not a ZIP archive');
  const count = dv.getUint16(eocd + 10, true);
  let p = dv.getUint32(eocd + 16, true);
  const decoder = new TextDecoder();
  const entries = [];
  for (let i = 0; i < count && dv.getUint32(p, true) === CENTRAL; i += 1) {
    const nameLen = dv.getUint16(p + 28, true);
    entries.push({
      name: decoder.decode(u8.subarray(p + 46, p + 46 + nameLen)),
      method: dv.getUint16(p + 10, true),
      size: dv.getUint32(p + 20, true),
      header: dv.getUint32(p + 42, true),
    });
    p += 46 + nameLen + dv.getUint16(p + 30, true) + dv.getUint16(p + 32, true);
  }
  const read = async (entry) => {
    const h = entry.header;
    const start = h + 30 + dv.getUint16(h + 26, true) + dv.getUint16(h + 28, true);
    const raw = u8.subarray(start, start + entry.size);
    if (entry.method === 0) return raw;
    if (entry.method !== 8) throw new Error(`unsupported ZIP compression ${entry.method}`);
    const inflated = new Blob([raw]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
    return new Uint8Array(await new Response(inflated).arrayBuffer());
  };
  return { entries, read };
}

const MAX_MEMBERS = 36;

/** { members: [{name, url, score, yaw, pitch, pixels}], urls, summary } - call revoke(urls) when done. */
export async function readFaceset(path) {
  const res = await fetch(`/api/file?path=${encodeURIComponent(path)}`);
  if (!res.ok) throw new Error(`the file could not be read (HTTP ${res.status})`);
  const zip = parseZip(await res.arrayBuffer());
  let meta = null;
  const metaEntry = zip.entries.find((e) => e.name === 'metadata.json');
  if (metaEntry) {
    try { meta = JSON.parse(new TextDecoder().decode(await zip.read(metaEntry))); } catch { meta = null; }
  }
  const bySource = new Map((meta?.sources || []).map((s) => [s.reference_member, s]));
  const pngs = zip.entries
    .filter((e) => /^[^/]+\.png$/i.test(e.name))
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  const members = [];
  const urls = [];
  for (const entry of pngs.slice(0, MAX_MEMBERS)) {
    const url = URL.createObjectURL(new Blob([await zip.read(entry)], { type: 'image/png' }));
    urls.push(url);
    const s = bySource.get(entry.name);
    const score = Number(s?.quality?.score ?? s?.identity?.quality_confidence);
    members.push({
      name: entry.name, url,
      score: Number.isFinite(score) ? score : null,
      yaw: Number.isFinite(s?.geometry?.yaw) ? s.geometry.yaw : null,
      pitch: Number.isFinite(s?.geometry?.pitch) ? s.geometry.pitch : null,
      pixels: Number.isFinite(s?.quality?.face_pixels) ? s.quality.face_pixels : null,
    });
  }
  const scores = members.map((m) => m.score).filter((v) => v != null);
  return {
    members, urls,
    summary: {
      total: pngs.length,
      v2: !!meta,
      sourceName: meta?.source_name || '',
      rejected: Array.isArray(meta?.rejected) ? meta.rejected.length : null,
      minQuality: Number.isFinite(meta?.gates?.min_quality) ? meta.gates.min_quality : null,
      average: scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : null,
    },
  };
}

export const revokeAll = (urls) => urls.forEach((u) => URL.revokeObjectURL(u));
