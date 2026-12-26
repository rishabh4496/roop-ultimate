// The mesh-preview answer for `npm run dev` against the mock backend. Same shape as app/routes_engine3d_preview.py.
export function meshPreviewStub(cols = 24, rows = 32) {
  const vertices = [], normals = [], faces = [];
  for (let r = 0; r <= rows; r++) for (let c = 0; c <= cols; c++) {
    const v = (r / rows) * Math.PI, u = (c / cols - 0.5) * Math.PI * 1.3;
    const x = 0.72 * Math.sin(v) * Math.sin(u), y = Math.cos(v);
    const nose = 0.24 * Math.exp(-((u / 0.22) ** 2) - (((v - 1.7) / 0.28) ** 2));
    const z = 0.8 * Math.sin(v) * Math.cos(u) + nose;
    const n = Math.hypot(x, y, z) || 1;
    vertices.push([x, y, z]); normals.push([x / n, y / n, z / n]);
    if (r < rows && c < cols) { const a = r * (cols + 1) + c, b = a + cols + 1; faces.push([a, b, a + 1], [b, b + 1, a + 1]); }
  }
  // The screen refuses a mesh without the 68 landmarks the real route always sends.
  const landmarks3d = Array.from({ length: 68 }, (_, i) => vertices[(i * 11 + 40) % vertices.length]);
  return { vertices, faces, normals, poseEuler: { yaw: 0, pitch: 0, roll: 0 }, shCoeffs: [0.8, 0, 0, 0.4, 0, 0, 0, 0, 0], landmarks3d, sourceHash: 'dev-stub', mode: 'fallback' };
}
