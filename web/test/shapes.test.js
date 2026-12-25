import assert from "node:assert/strict";
import { test } from "node:test";
import * as S from "../src/figure.js";
import { meshOf } from "../src/mesh.js";

const face = { width: 0, jaw: 0, chin: 0, eye_size: 0, eye_gap: 0, nose_width: 0, nose_length: 0, mouth_width: 0, lip: 0, brow_height: 0 };
const body = { height_cm: 172, shoulder: 0, hip: 0, arm: 0, leg: 0, build: 0 };
const ends = (o, v) => Object.fromEntries(Object.keys(o).map((k) => [k, k === "height_cm" ? 172 : v]));

const check = (geo, name) => {
  const p = geo.attributes.position.array, n = geo.attributes.normal.array;
  assert.ok(p.length > 300, `${name} is empty`);
  assert.ok(p.every(Number.isFinite) && n.every(Number.isFinite), `${name} has broken points`);
  const uses = new Map(), i = geo.index.array;
  for (let t = 0; t < i.length; t += 3) for (const [a, b] of [[i[t], i[t + 1]], [i[t + 1], i[t + 2]], [i[t + 2], i[t]]]) {
    const k = a < b ? `${a}_${b}` : `${b}_${a}`; uses.set(k, (uses.get(k) ?? 0) + 1);
  }
  const open = [...uses.values()].filter((c) => c % 2).length;
  assert.equal(open, 0, `${name} has holes`);
};

test("the surface of a ball is where it should be", () => {
  const g = meshOf((x, y, z) => Math.hypot(x, y, z) - 5, [-7, -7, -7, 7, 7, 7], 0.8);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) assert.ok(Math.abs(Math.hypot(p.getX(i), p.getY(i), p.getZ(i)) - 5) < 0.02);
  check(g, "ball");
});

for (const v of [-1, 0, 1]) test(`every part is a closed surface with all sliders at ${v}`, () => {
  const F = S.frame(ends(body, v), ends(face, v)), H = S.headShape(F), c = H.c;
  check(meshOf(H.skin, [-23, F.y.neck - 16, -21, 23, c + 23, 23], 1), "head");
  check(meshOf(S.armShape(F), [-56, F.at(1.36)[1] - 3, -14, 56, F.y.neck + 3, 14], 1), "arms");
  check(meshOf(S.trouserShape(F, false), [-28, 5, -18, 28, F.y.waist, 18], 1.2), "trousers");
  for (const h of ["short", "receding", "bangs", "long"]) check(meshOf(S.hairShape(F, H, h, true), [-28, c - 44, -26, 28, c + 30, 26], 1.1, 1.9), h);
});

const G = { type: ["top", "dress", "jumpsuit", "shirt"], sleeve: ["sleeveless", "short", "elbow", "three-quarter", "long"], neck: ["round", "v", "wide", "high", "other"], length: ["cropped", "hip", "thigh", "knee", "long"], fit: ["tight", "regular", "loose"] };
test("every kind of garment in the fixed format can be cut", () => {
  const F = S.frame(body, face);
  for (let i = 0; i < 25; i++) {
    const g = { type: G.type[i % 4], sleeve: G.sleeve[i % 5], neck: G.neck[(i + 2 * Math.floor(i / 5)) % 5], length: G.length[(3 * i + 1) % 5], fit: G.fit[i % 3], collar: i % 2 === 1 };
    const s = S.garmentShape(F, g);
    check(meshOf(s.shape, [-62, 1, -34, 62, F.y.neck + 14, 34], 1.3, 1.8), JSON.stringify(g));
  }
});

test("speed", () => {
  const t = performance.now(), F = S.frame(body, face), H = S.headShape(F), c = H.c;
  meshOf(H.skin, [-22, F.y.neck - 5, -21, 22, c + 23, 23], 0.62);
  const a = performance.now();
  meshOf(S.hairShape(F, H, "short", false), [-26, c - 42, -24, 26, c + 28, 24], 0.66, 1.9);
  const b = performance.now();
  meshOf(S.garmentShape(F, { type: "top", sleeve: "short", neck: "round", length: "hip", fit: "regular", collar: false }).shape, [-50, 70, -26, 50, 138, 26], 0.85, 1.8);
  console.log("ms: head", Math.round(a - t), "hair", Math.round(b - a), "garment", Math.round(performance.now() - b));
});
