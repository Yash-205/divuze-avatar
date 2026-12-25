// The room around the avatar: light, floor, measuring tape, camera.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { Avatar } from "./look.js";

const MAT = "#1f6b5b", LINE = "rgba(214,240,226,", TAPE = "#ffcf33";

function matTexture() { // a tailor's cutting mat, one square is 10 cm
  const n = 1024, c = document.createElement("canvas"), g = c.getContext("2d");
  c.width = c.height = n;
  g.fillStyle = MAT; g.fillRect(0, 0, n, n);
  for (let i = 0; i <= 10; i++) {
    g.strokeStyle = LINE + (i % 5 ? "0.16)" : "0.42)"); g.lineWidth = i % 5 ? 1.5 : 3;
    const p = (i * n) / 10;
    g.beginPath(); g.moveTo(p, 0); g.lineTo(p, n); g.moveTo(0, p); g.lineTo(n, p); g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 16;
  return t;
}

function tapeTexture() {
  const c = document.createElement("canvas"), g = c.getContext("2d");
  c.width = 128; c.height = 4096;
  g.fillStyle = TAPE; g.fillRect(0, 0, 128, 4096);
  g.fillStyle = "#17201d"; g.textAlign = "center"; g.font = "700 40px 'Gabarito Variable', sans-serif";
  for (let cm = 0; cm <= 220; cm++) {
    const y = 4096 - (cm / 220) * 4096, w = cm % 10 === 0 ? 46 : cm % 5 === 0 ? 34 : 20;
    g.fillRect(0, y - 1.5, w, 3);
    if (cm % 10 === 0 && cm) g.fillText(String(cm), 86, y + 14);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 16;
  return t;
}

export class Stage {
  constructor(canvas) {
    this.canvas = canvas;
    const r = (this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true }));
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap;
    r.toneMapping = THREE.NeutralToneMapping; r.toneMappingExposure = 1.02;
    const s = (this.scene = new THREE.Scene());
    s.background = new THREE.Color(MAT);
    const pm = new THREE.PMREMGenerator(r);
    s.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture; s.environmentIntensity = 0.5;

    const map = matTexture(), mat = new THREE.MeshStandardMaterial({ map, roughness: 0.95 });
    const pts = [], R = 90; // the mat curves up behind the avatar
    for (let i = 0; i <= 24; i++) { const a = (i / 24) * (Math.PI / 2); pts.push([-120 - R * Math.sin(a), R - R * Math.cos(a)]); }
    const rows = [[420, 0], ...pts, [-120 - R, 700]], pos = [], uv = [], idx = [];
    let l = 0;
    rows.forEach(([z, y], i) => {
      if (i) l += Math.hypot(z - rows[i - 1][0], y - rows[i - 1][1]);
      for (const x of [-700, 700]) { pos.push(x, y, z); uv.push(x / 100, l / 100 + 0.2); }
      if (i) { const a = 2 * i - 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx); geo.computeVertexNormals();
    const wall = new THREE.Mesh(geo, mat); wall.receiveShadow = true; s.add(wall);

    const tape = new THREE.Mesh(new THREE.PlaneGeometry(6.8, 220), new THREE.MeshStandardMaterial({ map: tapeTexture(), roughness: 0.6, side: THREE.DoubleSide }));
    tape.position.set(-66, 110, -14); tape.castShadow = true;
    this.tape = new THREE.Group(); this.tape.add(tape);
    this.mark = new THREE.Mesh(new THREE.BoxGeometry(62, 0.7, 0.7), new THREE.MeshStandardMaterial({ color: TAPE, roughness: 0.6 }));
    this.tape.add(this.mark); s.add(this.tape);

    const key = new THREE.DirectionalLight("#fff3e2", 2.5); key.position.set(120, 260, 210);
    key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.radius = 5; key.shadow.normalBias = 0.6; key.shadow.bias = -0.0004;
    Object.assign(key.shadow.camera, { left: -120, right: 120, top: 210, bottom: -40, near: 50, far: 700 });
    key.target.position.set(0, 90, 0);
    const fill = new THREE.DirectionalLight("#cfe9ff", 0.7); fill.position.set(-180, 120, 160);
    const rim = new THREE.DirectionalLight("#dfffe9", 1.6); rim.position.set(-90, 220, -180);
    s.add(key, key.target, fill, rim, new THREE.HemisphereLight("#ffffff", "#5f8f80", 0.55));

    this.avatar = new Avatar(); s.add(this.avatar);
    this.camera = new THREE.PerspectiveCamera(24, 1, 10, 3000);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: true, enablePan: false, minPolarAngle: 0.9, maxPolarAngle: 1.62, rotateSpeed: 0.8 });
    this.look = { x: 0, y: 0 }; this.turn = 0; this.goal = 0; this.shot = "full"; this.still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    addEventListener("pointermove", (e) => {
      const b = canvas.getBoundingClientRect();
      this.aim = { x: Math.max(-1, Math.min(1, ((e.clientX - b.left) / b.width) * 2 - 1)), y: Math.max(-1, Math.min(1, ((e.clientY - b.top) / b.height) * 2 - 0.7)) };
    });
    new ResizeObserver(() => this.size()).observe(canvas.parentElement);
    this.time = 0;
  }

  size() {
    const b = this.canvas.parentElement.getBoundingClientRect();
    if (!b.width || !b.height) return;
    this.renderer.setSize(b.width, b.height, false);
    this.camera.aspect = b.width / b.height; this.camera.updateProjectionMatrix();
    this.view(this.shot, true);
    this.draw();
  }

  /** full: head to toe; face: portrait. */
  view(shot, now = false) {
    this.shot = shot;
    const h = this.height ?? 175, face = shot === "face";
    const slim = this.camera.aspect < 1.1;
    const target = new THREE.Vector3(face ? 0 : slim ? -26 : -14, face ? h * 0.84 : slim ? h * 0.5 : h * 0.455, 0), tall = face ? h * 0.46 : slim ? h * 1.48 : h * 1.3, wide = face ? h * 0.36 : slim ? 168 : 142;
    const t = Math.tan((this.camera.fov * Math.PI) / 360), d = Math.max(tall / 2 / t, wide / 2 / t / this.camera.aspect);
    this.controls.minDistance = d * 0.45; this.controls.maxDistance = d * 1.35;
    this.to = { target, pos: new THREE.Vector3(d * 0.12, target.y + d * (face ? 0.02 : 0.07), d * 0.99) };
    if (now || this.still) { this.controls.target.copy(target); this.camera.position.copy(this.to.pos); this.to = null; this.controls.update(); }
  }

  setHeight(cm) { this.height = cm; this.mark.position.set(-36, cm, -14); }
  spin(rad) { this.goal = rad; if (this.still) this.turn = rad; }

  draw(dt = 0) {
    const k = 1 - Math.exp(-dt * 7);
    if (this.to) {
      this.controls.target.lerp(this.to.target, k); this.camera.position.lerp(this.to.pos, k);
      if (this.camera.position.distanceTo(this.to.pos) < 0.5) this.to = null;
    }
    this.turn += (this.goal - this.turn) * k; this.avatar.rotation.y = this.turn;
    if (this.aim && !this.still) { this.look.x += (this.aim.x - this.look.x) * k; this.look.y += (this.aim.y - this.look.y) * k; }
    this.avatar.live(this.still ? 1 : this.time, this.look);
    this.controls.update(); this.renderer.render(this.scene, this.camera);
  }

  start() {
    let last = performance.now();
    this.renderer.setAnimationLoop((now) => {
      const dt = Math.min(Math.max(now - last, 0) / 1000, 0.05);
      last = now; this.time += dt;
      if (!document.hidden) this.draw(dt);
    });
  }
}
