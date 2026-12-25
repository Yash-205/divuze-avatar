// The cartoon person: shapes only, all original. Units are centimetres before the final height scale.
import { ball, both, clamp, curve, cutout, join, meshOf, mix, smooth, stick } from "./mesh.js";

/** All positions of the body, worked out once from the body numbers (-1..1). */
export function frame(body, face) {
  const L = 1 + 0.07 * body.leg, lift = 76 * (L - 1);
  const w = 1 + 0.07 * Math.max(body.build, 0) + 0.05 * Math.min(body.build, 0), deep = 1 + 0.2 * body.build;
  const y = { floor: 0, knee: 42 * L, crotch: 76 * L, hip: 84 + lift, waist: 96 + lift, chest: 112 + lift, shoulder: 121 + lift,
              neck: 126 + lift, head: 150 + lift };
  const sh = 17.6 * (1 + 0.09 * body.shoulder) * w, hip = 14.8 * (1 + 0.08 * body.hip) * w;
  const waist = mix(13.2, 13.2 * w * w * 1.05, clamp(Math.abs(body.build)));
  const rx = curve([[y.crotch - 4, hip], [y.hip, hip], [y.waist, waist], [y.chest, sh * 0.9], [y.shoulder, sh * 0.93], [y.neck + 4, sh * 0.8]]);
  const rz = curve([[y.crotch - 4, 10.2 * deep], [y.hip, 10.4 * deep], [y.waist, 9.2 * deep * (body.build > 0 ? 1.08 : 1)], [y.chest, 10 * (1 + 0.1 * body.build)], [y.shoulder, 7.6], [y.neck + 4, 6]]);
  const S = [sh * 0.9, y.shoulder - 2.2, -0.5], len = 50 * (1 + 0.07 * body.arm), tilt = 0.4;
  const dir = [Math.sin(tilt), -Math.cos(tilt), 0.05];
  const at = (s, z = 0) => [S[0] + dir[0] * len * s, S[1] + dir[1] * len * s, S[2] + dir[2] * len * s + z];
  const fat = 1 + 0.14 * body.build;
  return { y, rx, rz, S, len, dir, at, fat, hipX: hip * 0.56, legR: 7.2 * fat, face, tall: y.head + 23.5 };
}

const mirror = (f) => (x, y, z) => f(Math.abs(x), y, z);

/** Torso as a soft tube whose width and depth follow the body; `ease` is the room between body and cloth. */
export function torso(F, ease, x, y, z, bottom, flare = 0) {
  const Y = F.y;
  const low = Math.max(0, Y.hip - y);
  const a = F.rx(y) + ease + flare * low, b = F.rz(y) + ease + flare * low * 0.85;
  const p = 2.35, r = Math.pow(Math.pow(Math.abs(x) / a, p) + Math.pow(Math.abs(z) / b, p), 1 / p);
  const side = (r - 1) * Math.min(a, b) * 0.95;
  const slope = Y.shoulder + 5.2 + ease * 0.6 - 0.019 * x * x - y;
  return both(both(side, -slope * 0.9, 5), bottom - y, 0.8);
}

const arm = (F, ease, x, y, z) => {
  const e = F.at(0.5, -0.6), h = F.at(1);
  return join(stick(x, y, z, F.S, e, 4.7 * F.fat + ease, 3.8 * F.fat + ease), stick(x, y, z, e, h, 3.8 * F.fat + ease, 2.6 + ease), 2);
};

function hand(F, x, y, z) {
  const d = F.dir, w = F.at(1), n = [-d[1], d[0]]; // n points outwards, across the palm is z
  const at = (s, a, c) => [w[0] + d[0] * s + n[0] * a, w[1] + d[1] * s + n[1] * a, w[2] + c];
  const p = at(4.6, 0, 0.3);
  const u = (x - p[0]) * d[0] + (y - p[1]) * d[1], v = (x - p[0]) * n[0] + (y - p[1]) * n[1];
  let r = ball(u, v, z, 0, 0, p[2], 4.4, 2.1, 3.5);
  for (let i = 0; i < 4; i++) {
    const c = -2.6 + i * 1.75, l = [5, 6, 5.8, 4.6][i];
    r = join(r, stick(x, y, z, at(7.2, -0.1, c + 0.4), at(7.2 + l, -1.3, c * 0.92 + 0.4), 1.15, 0.95), 0.9);
  }
  return join(r, stick(x, y, z, at(3, -0.4, 2.6), at(7, -1.2, 5.2), 1.35, 1.05), 1.4);
}

const legs = (F, ease, x, y, z) => {
  const a = [F.hipX, F.y.crotch, 0], k = [F.hipX + 0.6, F.y.knee, 0.4], f = [F.hipX + 1, 7, -0.6];
  return join(stick(x, y, z, a, k, F.legR + ease, F.legR * 0.74 + ease), stick(x, y, z, k, f, F.legR * 0.74 + ease, F.legR * 0.52 + ease), 2);
};

// ---- head ----
export function headShape(F) {
  const f = F.face, c = F.y.head, W = 1 + 0.07 * f.width, J = 1 + 0.14 * f.jaw, chin = 1.5 * f.chin;
  const nose = { w: 2.5 * (1 + 0.28 * f.nose_width), l: 1.4 * f.nose_length };
  const eye = { x: 7.3 + 0.9 * f.eye_gap, y: c - 1.6, r: 4.5 * (1 + 0.16 * f.eye_size) };
  const mouth = { y: c - 13.4 - chin * 0.35 - nose.l * 0.3, w: 5.2 * (1 + 0.2 * f.mouth_width), lip: 1 + 0.4 * f.lip };
  const skull = (x, y, z) => {
    let d = ball(x, y, z, 0, c + 3.2, -0.8, 16.6 * W, 17.2, 17);
    d = join(d, ball(x, y, z, 0, c - 8 - chin * 0.4, 2.2, 13.2 * W * J, 11 + chin * 0.6, 12.6), 7);
    d = join(d, ball(x, y, z, 0, c - 16.4 - chin, 7.4, 5.2 * J, 4, 4.6), 6);
    return join(d, ball(x, y, z, 7.6 * W, c - 7.4, 8.6, 5, 4.6, 4.6), 5);
  };
  const lips = (x, y, z) => { // upper and lower, bent into a small smile
    const q = y - mouth.y - 0.034 * x * x, front = 14.2 + chin * 0.3 - 0.052 * x * x;
    const t = clamp(1 - x / mouth.w), h = mouth.lip * Math.sqrt(t) * 1.15;
    const up = ball(x, q, z, 0, 0.72 * mouth.lip, front, mouth.w, 0.35 + h * 0.75, 1.5), lo = ball(x, q, z, 0, -0.85 * mouth.lip, front - 0.1, mouth.w * 0.82, 0.4 + h, 1.7);
    return Math.min(up, lo);
  };
  const skin = mirror((x, y, z) => {
    let d = skull(x, y, z);
    d = cutout(d, ball(x, y, z, eye.x, eye.y, 17.4, eye.r * 1.15, eye.r * 1.05, 4.2), 3.2);
    d = join(d, stick(x, y, z, [0, c + 0.2, 13.6], [0, c - 6.6 - nose.l, 17], 1.3, 1.9), 3);
    d = join(d, ball(x, y, z, 0, c - 7.2 - nose.l, 17.2, nose.w * 0.95, 2.1, 2.3), 1.6);
    d = join(d, ball(x, y, z, nose.w * 0.95, c - 7.8 - nose.l, 15.6, 1.5, 1.45, 1.9), 1.4);
    // ears
    const ex = 16.3 * W, ear = cutout(ball(x, y, z, ex + 0.9, c - 2.6, -1.6, 1.9, 5, 3.5), ball(x, y, z, ex + 2.6, c - 2.4, -0.6, 1.6, 3.4, 2.1), 1);
    d = join(d, ear, 1.4);
    d = join(d, lips(x, y, z), 0.7);
    d += 0.42 * smooth(0.75, 0, Math.abs(y - mouth.y - 0.034 * x * x)) * smooth(mouth.w * 1.02, mouth.w * 0.7, x) * (z > 8 ? 1 : 0); // the line between the lips
    return join(d, stick(x, y, z, [0, F.y.neck - 6, -2], [0, c - 12, -1.6], 6.1 * (1 + 0.5 * (F.fat - 1)), 5.6), 4);
  });
  return { c, W, J, chin, eye, mouth, nose, skull: mirror(skull), lips: mirror(lips), skin };
}

// ---- hair, brows, beard, glasses ----
export function hairShape(F, H, style, wavy) {
  if (style === "bald") return null;
  const c = H.c;
  const line = { short: 12.6, receding: 15.2, bangs: 11, long: 12 }[style]; // height of the hairline on the forehead
  return (X, y, z) => {
    const x = Math.abs(X), s = H.skull(X, y, z);
    const ang = Math.atan2(X, z + 1), up = clamp((y - c) / 18);
    const crop = style === "short" || style === "receding"; // short at the sides, longer on top
    let thick = crop ? 0.7 + 3.4 * smooth(3, 17, y - c) * (style === "short" ? 1 : 0.7) : 1.5 + 2.7 * smooth(0, 15, y - c);
    if (crop) thick *= 1 - 0.45 * smooth(8, 15, z) * smooth(16, 10, y - c);
    if (style === "receding") thick = Math.max(thick, 1.15);
    const flow = wavy ? 1.3 * Math.sin(y * 0.55 + X * 0.25) : 0;
    const strands = Math.sin((ang + (X > -5 ? 0.12 : -0.12) * up) * 22 + flow * 1.4 + y * 0.16) * 0.34 + Math.sin(ang * 9 + y * 0.3 + flow) * 0.4;
    let d = s - thick + strands * (0.5 + 0.5 * up);
    // where the hair ends: forehead, temples, around the ears, neck
    const temple = style === "receding" ? 2.5 * smooth(3, 9, x) - 3 * smooth(4, 0, x) - 9 * smooth(11.5, 15, x) : crop ? 1 * smooth(4, 10, x) - 11.5 * smooth(11, 15, x) : style === "long" ? 3.4 * smooth(6, 0, Math.abs(X + 3)) - 0.055 * x * x : -4.2 * smooth(8, 14.5, x);
    const edge = mix(line + temple, style === "long" ? -40 : -9.5, smooth(3.5, -3.5, z + (style === "long" ? -3 : 0)));
    const side = style === "long" ? edge : mix(edge, -6.5, smooth(12, 15.5, x) * smooth(6, -1, z) * 0.6);
    d = both(d, side + Math.sin(X * 1.7) * (crop ? 0.12 : 0.35) - (y - c), crop ? 0.8 : 1.5);
    if (style === "short" || style === "receding") {
      const q = style === "short" ? 1 : 0.62; // a soft quiff swept to one side
      for (let i = 0; i < 6; i++) {
        const t = i / 5, bx = mix(-9.5, 8, t), h = 1 - Math.abs(t - 0.55) * 1.2;
        d = join(d, stick(X, y, z, [bx - 1, c + 17.2 + h * 2.2 * q, 1], [bx + 3, c + 15 + h * 4 * q, 9.6 + h * 2.4], 3.9 * q + 0.4, 2.1 * q), 1.5);
      }
    }
    if (style === "bangs") for (let i = 0; i < 7; i++) {
      const t = i / 6, bx = mix(-11.5, 11.5, t), bz = 14.2 - 0.036 * bx * bx;
      d = join(d, stick(X, y, z, [bx * 0.6, c + 18.6, bz * 0.5], [bx + 1.5, c + 6.4 + 1.6 * Math.abs(t - 0.5) + (i % 2) * 0.9, bz + 1.9], 4, 1.5), 1.5);
    }
    if (style === "long") {
      for (const m of [-1, 1]) for (let i = 0; i < 3; i++) { // swept away from the parting
        const r = m * (4 + i * 3.6);
        d = join(d, stick(X, y, z, [-3 + m * (1 + i), c + 18.4 - i * 0.4, 5 - i * 2.2], [-3 * (1 - i / 3) + r * 1.15 + m * 3.2, c + 8.6 - i * 3.2, 12.6 - i * 3.4], 3.4, 2.1), 2);
      }
      const w = wavy ? 1.4 * Math.sin(y * 0.36 + (X > 0 ? 0 : 1)) : 0, low = c - 34;
      const lock = stick(x, y, z, [14.6 * H.W + w, c + 3, -3], [13.6 + w, low, 1.5], 5.4, 3.2) + strands * 0.7;
      const back = ball(X, y, z, w * 0.6, c - 12, -9.6, 16.4, 23.5, 7) + strands * 0.7;
      d = join(join(d, lock, 3), back, 4);
      d = cutout(d, ball(x, y, z, 0, c - 5, 13, 13.6 * H.W, 17, 11), 2);
    }
    return d;
  };
}

export const browShape = (F, H) => {
  const y = H.eye.y + 7.4 + 1.3 * F.face.brow_height, x0 = H.eye.x;
  return mirror((x, Y, z) => {
    const t = clamp((x - x0 + 4.4) / 9.2), h = 1.7 * Math.sin(t * 2.2 + 0.35) - 0.6;
    const zz = 15.2 - 0.034 * x * x + 0.3;
    return ball(x, Y - y - h, z, x0 + 0.2, 0, zz, 4.9, mix(1.05, 0.6, t), 1.15);
  });
};

export function beardShape(F, H, kind) {
  if (kind === "none" || kind === "stubble") return null;
  const c = H.c, m = H.mouth;
  const tash = (x, y, z) => ball(x, y - 0.12 * (3.4 - x), z, 2.7, m.y + 3 , 14.9, 3.6, 0.95, 1.3);
  return mirror((x, y, z) => {
    const s = H.skull(x, y, z), grain = 0.16 * Math.sin(Math.atan2(x, z + 3) * 26 + y * 0.35) + 0.12 * Math.sin(Math.atan2(x, z + 3) * 11 - y * 0.5);
    let d = 1e3;
    if (kind !== "mustache") {
      const wide = kind === "full" ? 40 : 4.6, top = kind === "full" ? mix(m.y + 0.6, c - 3.5, smooth(7, 15, x)) : m.y - 1.4;
      d = s - (kind === "full" ? 1.5 : 1.2) + grain;
      d = both(d, y - top, 1.6);
      d = both(d, x - wide, 1.4);
      d = both(d, -(z + 1.5), 1.5);
      d = cutout(d, ball(x, y, z, 0, m.y + 0.2, 15.5, m.w + 1, 2.3, 5), 1.2);
    }
    return kind === "goatee" ? Math.min(d, tash(x, y, z)) : kind === "full" ? join(d, tash(x, y, z), 1) : tash(x, y, z);
  });
}

export const glassesShape = (H) => mirror((x, y, z) => {
  const e = H.eye, z0 = 17.6 - 0.02 * x * x, a = 6.2, b = 5.2, r = 2.6;
  const qx = Math.abs(x - e.x - 0.2) - a + r, qy = Math.abs(y - e.y) - b + r;
  const rim = Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
  let d = Math.hypot(rim, z - z0) - 0.55;
  d = Math.min(d, stick(x, y, z, [0, e.y + 1.6, 17.9], [e.x - a + 0.4, e.y + 0.9, 17.3], 0.5, 0.5));
  return Math.min(d, stick(x, y, z, [e.x + a, e.y + 1.4, 16.3], [17.6 * H.W, e.y + 1, -1], 0.55, 0.5));
});

// ---- clothes ----
export const NECK = { round: [6.6, 5], wide: [9.4, 6], v: [6.4, 12], high: [0, 0], other: [6.6, 5] };
const HEM = { cropped: 0.35, hip: 0, thigh: -0.35, knee: -1, long: -1.75 };
const SLEEVE = { sleeveless: 0, short: 0.36, elbow: 0.52, "three-quarter": 0.76, long: 1.01 };
export const EASE = { tight: 1.1, regular: 2.3, loose: 4.2 };

/** The blank garment for a description that follows the fixed format. */
export function garmentShape(F, g) {
  const ease = EASE[g.fit], Y = F.y;
  const span = g.length === "cropped" ? HEM.cropped * 30 : HEM[g.length] * (Y.hip - Y.knee);
  const suit = g.type === "jumpsuit";
  const hem = suit ? Y.crotch - 6 : Math.max(Y.hip - 6.5 + span, 10), dress = hem < Y.hip - 12 && !suit;
  const flare = dress ? { tight: 0.03, regular: 0.13, loose: 0.24 }[g.fit] : 0;
  const s = SLEEVE[g.sleeve], cuff = F.at(s), puff = g.type === "sweater" || g.type === "jacket" ? 0.7 : 0;
  const [nw, nd] = NECK[g.neck], neckY = Y.neck + 1.5;
  const wear = Math.max(ease - 0.9, 0.5) + puff;
  const pleat = (x, y, z) => (dress ? Math.cos(Math.atan2(x, z) * 9) * 0.035 * Math.max(0, Y.hip - 4 - y) * (g.fit === "tight" ? 0.15 : 1) : 0);
  const body = (x, y, z) => {
    let d = both(torso(F, ease + puff, x, y, z, hem - 30, flare) + pleat(x, y, z), hem - y, 0.8);
    if (!dress) d += 0.3 * Math.sin(y * 0.62 + Math.abs(x) * 0.5) * smooth(Y.chest, Y.waist, y) * smooth(4, 11, Math.abs(x)) * (ease / 2.3);
    return d;
  };
  const sleeve = (x, y, z) => {
    if (!s) return 1e3;
    const e = F.at(Math.min(s, 0.5), -0.6), r0 = 5.1 * F.fat + wear, r1 = mix(4.4, 2.9, clamp(s * 2 - 1)) * F.fat + wear * mix(1.15, 0.75, s);
    const far = F.at(s + 0.12, s > 0.5 ? 0 : -0.6);
    let d = stick(x, y, z, F.S, e, r0, mix(r0, 3.9 * F.fat + wear, clamp(s * 2)));
    d = s > 0.5 ? join(d, stick(x, y, z, e, far, 3.9 * F.fat + wear, r1), 2) : Math.min(d, stick(x, y, z, e, far, mix(r0, 3.9 * F.fat + wear, s * 2), r1 + 0.4));
    d += 0.28 * Math.sin(y * 0.9 + x * 0.4) * smooth(0.05, 0.3, s) * (s > 0.5 ? smooth(F.S[1] - 14, F.S[1] - 26, y) : 0.2);
    const along = (x - cuff[0]) * F.dir[0] + (y - cuff[1]) * F.dir[1] + (z - cuff[2]) * F.dir[2];
    d = both(d, along, 0.8);
    return wear > 1.7 ? cutout(d, Math.max(arm(F, wear - 1.6, x, y, z), -along - 3.2), 0.6) : d;
  };
  const legsOf = (x, y, z) => cutout(both(legs(F, ease * 0.8, x, y, z), 9 - y, 0.8), Math.max(legs(F, ease * 0.8 - 1.2, x, y, z), y - 12), 0.5);
  const shape = mirror((x, y, z) => {
    let d = body(x, y, z);
    if (s) d = join(d, sleeve(x, y, z), 4.5);
    else d = cutout(d, ball(x, y, z, F.S[0] + 4.4, Y.shoulder - 1.5, 0, 6.2 + ease * 0.2, 9.5, 13), 0.9);
    if (suit) d = join(d, legsOf(x, y, z), 4);
    else if (ease > 2) d = cutout(d, Math.max(torso(F, ease + puff - 1.9, x, y, z, hem - 30, flare) + pleat(x, y, z), y - hem - 4.5), 0.5); // hollow at the hem
    if (nw) {
      const hole = g.neck === "v" && z > 0
        ? Math.max((x * nd + (neckY - y - nd) * nw) / Math.hypot(nw, nd) - 0.2, neckY - nd - 2 - y, -z) : ball(x, y, z, 0, neckY + 1.6, 1 + (z > 0 ? 1.4 : -1.4), nw, z > 0 ? nd + 1.6 : 4.4, 13);
      const open = Math.min(hole, ball(x, y, z, 0, neckY + 3.4, -0.6, nw + 0.5, 6, 9));
      if (!g.collar) d -= 0.5 * smooth(2, 1.5, open); // a ribbed edge
      d = cutout(d, open, 0.7);
    } else {
      const roll = Math.max(Math.hypot(x, (z + 1.6) * 1.04) - 8.7, Math.abs(y - Y.neck - 1.5) - 4.6);
      d = cutout(join(d, roll - 0.6, 2.4), Math.max(Math.hypot(x, z + 1.8) - 7.4, Y.neck + 3 - y), 0.5);
    }
    if (g.collar && nw) { // two soft wings lying on the shoulders
      const rr = Math.hypot(x, (z + 1.4) * 0.92), top = Y.neck + 2.4 - 0.36 * Math.max(z, -4) * 0.9;
      const drop = 4.4 + 3.2 * smooth(3, 9, z) * smooth(9, 4, x);
      const cone = Math.abs(rr - 7.7 - (top - y) * 0.62) - 0.75;
      let wing = Math.max(cone, y - top, top - drop - y);
      if (z > 0) wing = Math.max(wing, 0.5 + 0.5 * (top - y) - x);
      d = Math.min(d, wing - 0.3);
    }
    return d;
  });
  /** Positive on sleeves, negative on the torso, 0 at the seam. */
  const part = (x, y, z) => (s ? body(Math.abs(x), y, z) - sleeve(Math.abs(x), y, z) : -9);
  return { shape, part, skirt: dress && g.type === "dress", hem: suit ? 9 : hem, dress, suit, sleeve: s, ease, top: Y.shoulder + 5.5 };
}

/** What is always worn under or with the garment. */
export const trouserShape = (F, short) => mirror((x, y, z) => {
  const Y = F.y, end = short ? Y.knee + 9 : 9, e = short ? 1.5 : 1.7;
  let d = legs(F, e + (short ? 0 : 0.8 * smooth(Y.knee, 8, y)), x, y, z);
  d = join(d, both(torso(F, -0.9, x, y, z, Y.crotch - 3), y - Y.hip - 7, 0.8), 3.5);
  d += 0.25 * Math.sin(y * 0.8 + x) * smooth(26, 12, y);
  return cutout(both(d, end - y, 0.7), Math.max(legs(F, 0.4, x, y, z), y - end - 3), 0.5);
});

export const armShape = (F) => mirror((x, y, z) => {
  const d = join(arm(F, 0, x, y, z), hand(F, x, y, z), 2.2);
  return join(d, both(torso(F, -0.4, x, y, z, F.y.chest - 6), F.y.chest - 4 - y, 1), 4);
});
export const legShape = (F) => mirror((x, y, z) => Math.max(legs(F, 0, x, y, z), y - F.y.crotch + 6));
export const shoeShape = (F) => mirror((x, y, z) => {
  const a = F.hipX + 1.4;
  let d = join(ball(x, y, z, a, 4.6, -1.5, 5, 5.6, 7), ball(x, y, z, a + 0.7, 3.4, 7.5, 5.3, 4.2, 8.4), 5);
  d = join(d, stick(x, y, z, [a - 0.4, 6, -1.6], [a - 0.4, 9.5, -1], 5, 4.5), 2);
  return both(d, 0.1 - y, 0.8);
});

export { meshOf };
