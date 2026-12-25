// Builds the visible avatar from the shapes: colours, eyes, cloth.
import * as THREE from "three";
import { clamp, meshOf as exact, mix, smooth } from "./mesh.js";
import * as S from "./figure.js";

const lin = (hex) => new THREE.Color(hex);
const paint = (geo, fn) => {
  const p = geo.attributes.position, n = geo.attributes.normal, c = new Float32Array(p.count * 3), q = new THREE.Color();
  for (let i = 0; i < p.count; i++) {
    fn(q, p.getX(i), p.getY(i), p.getZ(i), n.getX(i), n.getY(i), n.getZ(i));
    c.set([q.r, q.g, q.b], i * 3);
  }
  geo.setAttribute("color", new THREE.BufferAttribute(c, 3));
  return geo;
};

let rough = 1; // above 1 while a slider is moving: bigger triangles, faster
const meshOf = (f, box, cell, slack) => exact(f, box, cell * rough, slack, rough > 1 ? 1 : 2);

/** Skin: light that has gone through a little skin is warmer, so the shadow edge is reddened. */
function skinMaterial() {
  const m = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.56, sheen: 0.35, sheenRoughness: 0.5, sheenColor: new THREE.Color("#ff9d7a") });
  m.onBeforeCompile = (s) => {
    s.fragmentShader = s.fragmentShader.replace("#include <opaque_fragment>", `
      float edge = 1.0 - clamp(dot(normalize(vViewPosition), normal), 0.0, 1.0);
      outgoingLight += diffuseColor.rgb * vec3(0.13, 0.03, 0.015) * (0.25 + edge);
      #include <opaque_fragment>`);
  };
  return m;
}

function eyeTexture(colour) {
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  const g = c.getContext("2d");
  g.fillStyle = "#fdfbf8"; g.fillRect(0, 0, 512, 512);
  const ring = (r, f) => { g.beginPath(); g.arc(256, 256, r, 0, 7); g.fillStyle = f; g.fill(); };
  const b = new THREE.Color(colour), dark = "#" + b.clone().multiplyScalar(0.25).getHexString(), light = "#" + b.clone().lerp(new THREE.Color("#ffd9a0"), 0.3).getHexString();
  ring(112, dark);
  const q = g.createRadialGradient(256, 300, 10, 256, 256, 106);
  q.addColorStop(0, light); q.addColorStop(1, colour);
  ring(104, q);
  g.globalAlpha = 0.25;
  for (let i = 0; i < 60; i++) { const a = (i / 60) * 6.283; g.strokeStyle = i % 2 ? dark : light; g.lineWidth = 3; g.beginPath(); g.moveTo(256 + 50 * Math.cos(a), 256 + 50 * Math.sin(a)); g.lineTo(256 + 100 * Math.cos(a), 256 + 100 * Math.sin(a)); g.stroke(); }
  g.globalAlpha = 1;
  ring(54, "#0d0a09");
  g.fillStyle = "#fff"; g.beginPath(); g.arc(222, 216, 24, 0, 7); g.fill();
  g.globalAlpha = 0.8; g.beginPath(); g.arc(296, 300, 10, 0, 7); g.fill();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}

/** Cloth: one picture with the front, the back and four sleeve halves, laid on by the shape of the body. */
function clothMaterial(atlas, F, G) {
  const m = new THREE.MeshPhysicalMaterial({ roughness: 0.86, sheen: 0.4, sheenRoughness: 0.7, sheenColor: new THREE.Color("#ffffff").multiplyScalar(0.25), side: THREE.DoubleSide });
  const u = {
    atlas: { value: atlas }, tb: { value: new THREE.Vector2(G.top, G.hem) }, arm0: { value: new THREE.Vector3(...F.S) },
    armD: { value: new THREE.Vector3(...F.dir).normalize() }, armL: { value: Math.max(G.sleeve, 0.05) * F.len },
  };
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, u);
    s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute float part; attribute vec2 around; varying float vPart; varying vec2 vAround; varying vec3 vP;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvPart = part; vAround = around; vP = position;");
    s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>
      uniform sampler2D atlas; uniform vec2 tb; uniform vec3 arm0, armD; uniform float armL;
      varying float vPart; varying vec2 vAround; varying vec3 vP;
      vec3 cell(vec2 uv, vec4 box) { uv = clamp(uv, 0.006, 0.994); return texture2D(atlas, box.xy + uv * box.zw).rgb; }`)
      .replace("#include <map_fragment>", `
      float z = vAround.y, back = z < 0.0 ? 1.0 : 0.0;
      vec2 t = vec2(0.5 + atan(vAround.x, abs(z)) / PI, (vP.y - tb.y) / (tb.x - tb.y));
      if (back > 0.5) t.x = 1.0 - t.x;
      vec3 body = cell(t, vec4(back * 0.5, 0.5, 0.5, 0.5));
      float sx = vP.x < 0.0 ? -1.0 : 1.0;
      vec3 q = vec3(abs(vP.x), vP.yz) - arm0;
      float along = dot(q, armD);
      vec3 out3 = normalize(vec3(-armD.y, armD.x, 0.0));
      float side = atan(dot(q - along * armD, out3), abs(q.z)) / PI + 0.5;
      float quarter = back * 2.0 + (sx > 0.0 ? 1.0 : 0.0);
      vec3 slv = cell(vec2(side, 1.0 - along / armL), vec4(quarter * 0.25, 0.0, 0.25, 0.5));
      float w = fwidth(vPart) + 0.02;
      vec3 cloth = mix(body, slv, smoothstep(-w, w, vPart));
      cloth *= 1.0 - 0.16 * (1.0 - smoothstep(0.0, 0.22, abs(vPart))) * step(-8.0, vPart);
      if (!gl_FrontFacing) cloth *= 0.45;
      diffuseColor.rgb *= cloth;`);
  };
  return m;
}

const dispose = (o) => o.traverse((c) => { c.geometry?.dispose(); if (c.material) { c.material.map?.dispose(); c.material.dispose(); } });

export class Avatar extends THREE.Group {
  constructor() {
    super();
    this.person = new THREE.Group(); this.clothes = new THREE.Group();
    this.add(this.person, this.clothes);
    this.lids = []; this.eyes = [];
  }

  setPerson(face, body, draft = false) {
    rough = draft ? 1.9 : 1;
    const newBody = !this.body || this.bodyRough !== rough || JSON.stringify(body) !== JSON.stringify(this.body);
    dispose(this.person); this.person.clear(); this.lids = []; this.eyes = [];
    const F = (this.F = S.frame(body, face)), H = S.headShape(F), c = H.c;
    const skin = lin(face.skin), hair = lin(face.hair_colour), dark = skin.clone().multiplyScalar(0.55);
    const blush = skin.clone().lerp(new THREE.Color("#e0402f"), 0.26), lip = skin.clone().lerp(new THREE.Color("#a83440"), 0.3);
    const mat = skinMaterial(), hairMat = new THREE.MeshPhysicalMaterial({ color: hair, roughness: 0.5, sheen: 0.5, sheenColor: hair.clone().lerp(new THREE.Color("#ffffff"), 0.35), sheenRoughness: 0.35 });
    const put = (geo, m, name) => { const o = new THREE.Mesh(geo, m); o.name = name; o.castShadow = o.receiveShadow = true; this.person.add(o); return o; };

    const R = 22;
    const head = meshOf(H.skin, [-R, F.y.neck - 5, -21, R, c + 23, 23], 0.62);
    paint(head, (q, x, y, z) => {
      const a = Math.abs(x);
      q.copy(skin);
      const spot = (cx, cy, r) => Math.max(0, 1 - ((a - cx) ** 2 + (y - cy) ** 2) / (r * r));
      if (z > 4) q.lerp(blush, 0.75 * spot(9.6, c - 7.6, 6) + 0.5 * spot(0, c - 7.4 - H.nose.l, 3.6));
      if (z < 4 && a > 15.6 * H.W) q.lerp(blush, 0.5);
      if (face.beard === "stubble" || face.beard === "full" || face.beard === "goatee") {
        const jaw = smooth(H.mouth.y + 3, H.mouth.y - 1.5, y) * smooth(-4, 2, z) + smooth(8, 14, a) * smooth(c - 3, c - 8, y) * smooth(-4, 1, z);
        q.lerp(hair, 0.34 * clamp(jaw) * (face.beard === "goatee" ? smooth(8, 4, a) : 1));
      }
      if (z > 6 && Math.abs(y - H.mouth.y - 0.034 * a * a) < 3.4) q.lerp(lip, smooth(0.35, 0.02, H.lips(x, y, z)) );
      if (z > 6) q.lerp(dark, 0.8 * smooth(0.6, 0.1, Math.abs(y - H.mouth.y - 0.034 * a * a)) * smooth(H.mouth.w * 0.96, H.mouth.w * 0.8, a));
    });
    put(head, mat, "head");
    put(paint(meshOf(S.armShape(F), [-52, F.at(1.36)[1] - 3, -14, 52, F.y.neck + 3, 14], 0.8), (q) => q.copy(skin)), mat, "arms");
    put(paint(meshOf(S.legShape(F), [-24, 4, -12, 24, F.y.crotch, 12], 1), (q) => q.copy(skin)), mat, "legs");
    put(meshOf(S.browShape(F, H), [-17, c, 5, 17, c + 14, 20], 0.42), hairMat, "brows");
    const hs = S.hairShape(F, H, face.hair, face.hair_texture === "wavy");
    if (hs) put(meshOf(hs, [-26, c - 42, -24, 26, c + 28, 24], 0.66, 1.9), hairMat, "hair");
    const bs = S.beardShape(F, H, face.beard);
    if (bs) put(meshOf(bs, [-20, c - 26, -6, 20, c, 22], 0.55, 1.9), hairMat, "beard");

    const eyeMap = eyeTexture("#4a2c1a"), e = H.eye;
    for (const s of [-1, 1]) {
      const g = new THREE.Group();
      g.position.set(s * e.x, e.y, 15.2 - 0.034 * e.x * e.x - e.r * 0.72);
      const geo = new THREE.SphereGeometry(e.r, 48, 36), p = geo.attributes.position, uv = geo.attributes.uv;
      for (let i = 0; i < p.count; i++) uv.setXY(i, 0.5 + (p.getX(i) / e.r) * 0.47, 0.5 + (p.getY(i) / e.r) * 0.47);
      const ball = new THREE.Mesh(geo, new THREE.MeshPhysicalMaterial({ map: eyeMap, roughness: 0.12, clearcoat: 1, clearcoatRoughness: 0.05 }));
      const lidMat = skinMaterial(); lidMat.vertexColors = false; lidMat.color.copy(skin).multiplyScalar(0.96); lidMat.side = THREE.DoubleSide;
      const lid = (up) => {
        const h = new THREE.Group();
        const shell = new THREE.Mesh(new THREE.SphereGeometry(e.r * 1.07, 40, 20, 0, Math.PI * 2, 0, Math.PI / 2), lidMat);
        const lash = new THREE.Mesh(new THREE.TorusGeometry(e.r * 1.07, up ? 0.3 : 0.1, 10, 60), new THREE.MeshStandardMaterial({ color: up ? "#1a1210" : dark, roughness: 0.6 }));
        lash.rotation.x = Math.PI / 2;
        h.add(shell, lash); h.scale.y = up ? 1 : -1;
        return h;
      };
      const top = lid(true), low = lid(false);
      top.rotation.x = -0.5; low.rotation.x = 0.62;
      top.rotation.z = -s * 0.06;
      g.add(ball, top, low);
      this.lids.push(top); this.eyes.push(ball);
      this.person.add(g);
    }
    if (face.glasses) {
      put(meshOf(S.glassesShape(H), [-21, c - 10, -4, 21, c + 8, 20], 0.4, 2.2), new THREE.MeshPhysicalMaterial({ color: "#1c1c22", roughness: 0.25, clearcoat: 0.6 }), "glasses");
    }
    this.body = { ...body };
    this.scale.setScalar(body.height_cm / F.tall);
    this.H = H;
    this.bodyRough = rough;
    if (newBody) this.wear(this.garment ?? null, this.atlas ?? null, draft);
  }

  /** garment: a description in the fixed format, or null for the plain outfit. */
  wear(garment, atlas, draft = false) {
    rough = draft ? 1.9 : 1;
    dispose(this.clothes); this.clothes.clear();
    this.garment = garment; this.atlas = atlas;
    const F = this.F, g = garment ?? { type: "top", sleeve: "short", neck: "round", collar: false, length: "hip", fit: "regular" };
    const G = S.garmentShape(F, g);
    const reach = Math.max(F.rx(F.y.hip) + G.ease + 24, F.at(G.sleeve + 0.15)[0] + 11);
    const geo = meshOf(G.shape, [-reach, Math.max(G.hem - 4, 3), -26, reach, F.y.neck + 12, 26], G.dress || G.suit ? 1 : 0.85, 1.8);
    const p = geo.attributes.position, part = new Float32Array(p.count), around = new Float32Array(p.count * 2);
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
      part[i] = G.part(x, y, z);
      around[2 * i] = x / (F.rx(y) + G.ease); around[2 * i + 1] = z / (F.rz(y) + G.ease);
    }
    geo.setAttribute("part", new THREE.BufferAttribute(part, 1));
    geo.setAttribute("around", new THREE.BufferAttribute(around, 2));
    const m = garment && atlas ? clothMaterial(atlas, F, G) : new THREE.MeshPhysicalMaterial({ color: "#f3f1ea", roughness: 0.85, sheen: 0.4, side: THREE.DoubleSide });
    const add = (geo2, mat, name) => { const o = new THREE.Mesh(geo2, mat); o.name = name; o.castShadow = o.receiveShadow = true; this.clothes.add(o); };
    add(geo, m, "garment");
    const short = G.skirt; // trousers under a kurta or long shirt, shorts under a dress
    if (!G.suit) add(meshOf(S.trouserShape(F, short), [-26, 5, -16, 26, F.y.waist, 16], 0.95), new THREE.MeshStandardMaterial({ color: short ? "#2a2f3a" : "#3d5573", roughness: 0.9 }), "trousers");
    add(paint(meshOf(S.shoeShape(F), [-22, -1, -13, 22, 14, 20], 0.6), (q, x, y) => q.set(y < 1.7 ? "#d9d5cb" : "#fbfaf6")), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6 }), "shoes");
  }

  /** Small signs of life: breathing, blinking and looking at the pointer. */
  live(t, look) {
    const blink = Math.max(0, 1 - Math.abs(((t + 0.6) % 4.3) - 0.12) / 0.11);
    for (const l of this.lids) l.rotation.x = mix(-0.5, 0.92, blink);
    for (const e of this.eyes) e.rotation.set(look.y * 0.22, look.x * 0.3, 0);
    const s = this.body ? this.body.height_cm / this.F.tall : 1, b = 1 + 0.0022 * Math.sin(t * 1.7);
    this.scale.set(s, s * b, s);
  }
}
