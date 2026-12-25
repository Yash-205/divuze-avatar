// Turns a distance function into a smooth mesh (surface nets on a sparse grid).
import * as THREE from "three";

const B = 6; // grid cells per block side

/** f(x, y, z) -> distance; bounds [x0, y0, z0, x1, y1, z1]; cell: grid size. */
export function meshOf(f, bounds, cell, slack = 1.6, slides = 2) {
  const [x0, y0, z0, x1, y1, z1] = bounds;
  const nx = Math.ceil((x1 - x0) / cell / B) * B + 1;
  const ny = Math.ceil((y1 - y0) / cell / B) * B + 1;
  const nz = Math.ceil((z1 - z0) / cell / B) * B + 1;
  const grid = new Float32Array(nx * ny * nz).fill(1e3);
  const at = (i, j, k) => i + nx * (j + ny * k);
  const half = (B * cell) / 2, reach = half * Math.sqrt(3) * slack;
  for (let k = 0; k < nz - 1; k += B) for (let j = 0; j < ny - 1; j += B) for (let i = 0; i < nx - 1; i += B) {
    const d = f(x0 + i * cell + half, y0 + j * cell + half, z0 + k * cell + half);
    if (Math.abs(d) > reach) {
      if (d < 0) for (let c = 0; c <= B; c++) for (let b = 0; b <= B; b++) for (let a = 0; a <= B; a++) {
        const q = at(i + a, j + b, k + c);
        if (grid[q] === 1e3) grid[q] = d;
      }
      continue;
    }
    for (let c = 0; c <= B; c++) for (let b = 0; b <= B; b++) for (let a = 0; a <= B; a++) {
      grid[at(i + a, j + b, k + c)] = f(x0 + (i + a) * cell, y0 + (j + b) * cell, z0 + (k + c) * cell);
    }
  }
  const ids = new Int32Array(nx * ny * nz).fill(-1), pos = [];
  const cx = [0, 1, 0, 1, 0, 1, 0, 1], cy = [0, 0, 1, 1, 0, 0, 1, 1], cz = [0, 0, 0, 0, 1, 1, 1, 1];
  const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  const v = new Float32Array(8);
  for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    let inside = 0;
    for (let c = 0; c < 8; c++) {
      v[c] = grid[at(i + cx[c], j + cy[c], k + cz[c])];
      if (v[c] < 0) inside++;
    }
    if (inside === 0 || inside === 8) continue;
    let sx = 0, sy = 0, sz = 0, n = 0;
    for (const [a, b] of edges) {
      if (v[a] < 0 === v[b] < 0) continue;
      const t = v[a] / (v[a] - v[b]);
      sx += cx[a] + t * (cx[b] - cx[a]); sy += cy[a] + t * (cy[b] - cy[a]); sz += cz[a] + t * (cz[b] - cz[a]);
      n++;
    }
    ids[at(i, j, k)] = pos.length / 3;
    pos.push(x0 + (i + sx / n) * cell, y0 + (j + sy / n) * cell, z0 + (k + sz / n) * cell);
  }
  const index = [];
  const quad = (a, b, c, d, flip) => (flip ? index.push(a, c, b, a, d, c) : index.push(a, b, c, a, c, d));
  for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) {
    const s = grid[at(i, j, k)] < 0;
    if (s !== grid[at(i + 1, j, k)] < 0)
      quad(ids[at(i, j - 1, k - 1)], ids[at(i, j, k - 1)], ids[at(i, j, k)], ids[at(i, j - 1, k)], !s);
    if (s !== grid[at(i, j + 1, k)] < 0)
      quad(ids[at(i - 1, j, k - 1)], ids[at(i - 1, j, k)], ids[at(i, j, k)], ids[at(i, j, k - 1)], !s);
    if (s !== grid[at(i, j, k + 1)] < 0)
      quad(ids[at(i - 1, j - 1, k)], ids[at(i, j - 1, k)], ids[at(i, j, k)], ids[at(i - 1, j, k)], !s);
  }
  const p = new Float32Array(pos), nrm = new Float32Array(pos.length), e = cell * 0.35;
  const grad = (x, y, z) => {
    const a = f(x + e, y - e, z - e), b = f(x - e, y - e, z + e), c = f(x - e, y + e, z - e), d = f(x + e, y + e, z + e);
    let gx = a - b - c + d, gy = -a - b + c + d, gz = -a + b - c + d;
    const l = Math.hypot(gx, gy, gz) || 1;
    return [gx / l, gy / l, gz / l, l / (4 * e)];
  };
  for (let q = 0; q < p.length; q += 3) {
    for (let r = 0; r < slides; r++) { // slide every point onto the exact surface
      const g = grad(p[q], p[q + 1], p[q + 2]);
      const m = Math.max(-cell, Math.min(cell, f(p[q], p[q + 1], p[q + 2]) / Math.max(g[3], 0.4))) * 0.8;
      p[q] -= g[0] * m; p[q + 1] -= g[1] * m; p[q + 2] -= g[2] * m;
    }
    const g = grad(p[q], p[q + 1], p[q + 2]);
    nrm[q] = g[0]; nrm[q + 1] = g[1]; nrm[q + 2] = g[2];
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(p, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(nrm, 3));
  geo.setIndex(index);
  return geo;
}

// ---- small shape functions ----
export const mix = (a, b, t) => a + (b - a) * t;
export const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
export const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };
export const join = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; };
export const cutout = (a, b, k) => -join(-a, b, k); // a without b
export const both = (a, b, k) => -join(-a, -b, k);
export const ball = (x, y, z, cx, cy, cz, rx, ry = rx, rz = rx) => {
  const a = (x - cx) / rx, b = (y - cy) / ry, c = (z - cz) / rz, k = Math.hypot(a, b, c);
  const g = Math.hypot(a / rx, b / ry, c / rz);
  return g < 1e-6 ? -Math.min(rx, ry, rz) : (k * (k - 1)) / g;
};
/** A rounded stick from a to b whose thickness goes from ra to rb. */
export const stick = (x, y, z, a, b, ra, rb) => {
  const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
  const t = clamp(((x - a[0]) * dx + (y - a[1]) * dy + (z - a[2]) * dz) / (dx * dx + dy * dy + dz * dz));
  return Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy, z - a[2] - t * dz) - mix(ra, rb, t);
};
/** Smooth curve through (x, y) pairs given with rising x. */
export const curve = (pts) => (v) => {
  if (v <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) if (v <= pts[i][0]) {
    const [a, b] = [pts[i - 1], pts[i]], h = b[0] - a[0], t = (v - a[0]) / h;
    const m = (j) => {
      if (j <= 0 || j >= pts.length - 1) return 0;
      const l = (pts[j][1] - pts[j - 1][1]) / (pts[j][0] - pts[j - 1][0]), r = (pts[j + 1][1] - pts[j][1]) / (pts[j + 1][0] - pts[j][0]);
      return l * r <= 0 ? 0 : (2 * l * r) / (l + r);
    };
    const t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * a[1] + (t3 - 2 * t2 + t) * h * m(i - 1) + (-2 * t3 + 3 * t2) * b[1] + (t3 - t2) * h * m(i);
  }
  return pts[pts.length - 1][1];
};
