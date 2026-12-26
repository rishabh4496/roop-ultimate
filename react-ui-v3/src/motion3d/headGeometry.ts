import { BufferGeometry, Float32BufferAttribute, WireframeGeometry } from 'three';

function featureHeight(x: number, y: number): number {
  const g = (cx: number, cy: number, sx: number, sy: number) => Math.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2));
  return (
    0.055 * g(0, -0.72, 0.24, 0.12) +
    0.042 * (g(-0.34, -0.03, 0.17, 0.13) + g(0.34, -0.03, 0.17, 0.13)) +
    0.10 * (g(-0.22, 0.37, 0.17, 0.065) + g(0.22, 0.37, 0.17, 0.065)) -
    0.11 * (g(-0.22, 0.25, 0.13, 0.085) + g(0.22, 0.25, 0.13, 0.085)) +
    0.055 * (g(-0.22, 0.205, 0.10, 0.027) + g(0.22, 0.205, 0.10, 0.027)) +
    0.15 * g(0, 0.035, 0.075, 0.25) + 0.22 * g(0, -0.185, 0.12, 0.10) +
    0.075 * (g(-0.115, -0.245, 0.065, 0.06) + g(0.115, -0.245, 0.065, 0.06)) -
    0.04 * (g(-0.075, -0.292, 0.035, 0.024) + g(0.075, -0.292, 0.035, 0.024)) +
    0.075 * g(0, -0.385, 0.19, 0.035) - 0.065 * g(0, -0.421, 0.18, 0.016) + 0.075 * g(0, -0.463, 0.18, 0.038)
  );
}

function surface(x: number, y: number): number {
  const extent = Math.max(1e-8, 1 - (y / 1.1) ** 2);
  const rx = 0.76 * Math.sqrt(extent) * (0.91 + 0.09 * Math.min(1, Math.max(0, (y + 0.9) / 0.7)));
  const rz = 0.59 * Math.sqrt(extent);
  const front = Math.sqrt(Math.max(0, 1 - (x / rx) ** 2));
  return rz * front + featureHeight(x, y) * Math.pow(front, 1.25);
}

export function createMachinedHeadGeometry(): BufferGeometry {
  const rows = 40, segments = 48;
  const positions: number[] = [];
  const indices: number[] = [];
  for (let row = 0; row < rows; row += 1) {
    const y = -0.965 + row * (1.93 / (rows - 1));
    const extent = Math.max(1e-8, 1 - (y / 1.1) ** 2);
    const rx = 0.76 * Math.sqrt(extent) * (0.91 + 0.09 * Math.min(1, Math.max(0, (y + 0.9) / 0.7)));
    const rz = 0.59 * Math.sqrt(extent);
    for (let col = 0; col < segments; col += 1) {
      const theta = col * Math.PI * 2 / segments;
      const x = rx * Math.sin(theta);
      const z = rz * Math.cos(theta);
      positions.push(x, y, z + featureHeight(x, y) * Math.pow(Math.max(0, Math.cos(theta)), 1.25));
    }
  }
  const bottom = rows * segments, top = bottom + 1;
  positions.push(0, -1, 0, 0, 1, 0);
  for (let row = 0; row < rows - 1; row += 1) {
    for (let col = 0; col < segments; col += 1) {
      const a = row * segments + col;
      const b = row * segments + (col + 1) % segments;
      const c = (row + 1) * segments + col;
      const d = (row + 1) * segments + (col + 1) % segments;
      indices.push(a, b, c, b, d, c);
    }
  }
  for (let col = 0; col < segments; col += 1) {
    const next = (col + 1) % segments;
    indices.push(bottom, next, col);
    const a = (rows - 1) * segments + col, b = (rows - 1) * segments + next;
    indices.push(top, a, b);
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  return geometry;
}

export function createMeasuredWireframe(geometry: BufferGeometry): BufferGeometry {
  const source = new WireframeGeometry(geometry);
  const positions = source.getAttribute('position');
  const half: number[] = [];
  for (let index = 0; index < positions.count; index += 2) {
    if ((positions.getX(index) + positions.getX(index + 1)) / 2 < 0) continue;
    for (let corner = 0; corner < 2; corner += 1) {
      half.push(positions.getX(index + corner), positions.getY(index + corner), positions.getZ(index + corner));
    }
  }
  source.dispose();
  const result = new BufferGeometry();
  result.setAttribute('position', new Float32BufferAttribute(half, 3));
  return result;
}

export function createLandmarkTicks(): BufferGeometry {
  const points: number[] = [];
  for (let index = 0; index < 68; index += 1) {
    const angle = index / 68 * Math.PI * 2;
    const x = 0.43 * Math.sin(angle) + 0.13 * Math.sin(angle * 2.1);
    if (x < 0) continue;
    const y = 0.48 * Math.cos(angle) - 0.07;
    const z = surface(x, y) + 0.006;
    const length = 0.025;
    points.push(x, y, z, x + Math.sin(angle) * length, y + Math.cos(angle) * length, z + 0.002);
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(points, 3));
  return geometry;
}

export function createWitnessMark(): BufferGeometry {
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute([
    -0.19, 0.60, surface(-0.19, 0.60) + 0.012,
    -0.14, 0.61, surface(-0.14, 0.61) + 0.012,
    -0.17, 0.66, surface(-0.17, 0.66) + 0.012,
  ], 3));
  geometry.setIndex([0, 1, 2]);
  geometry.computeVertexNormals();
  return geometry;
}
