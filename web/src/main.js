import * as THREE from "three";
import { Stage } from "./stage.js";
import { keep, load } from "./store.js";

const $ = (s, r = document) => r.querySelector(s);
const el = (tag, props = {}, ...kids) => {
  const { data, ...rest } = props, e = Object.assign(document.createElement(tag), rest);
  for (const [k, v] of Object.entries(data ?? {})) e.setAttribute(k, v);
  e.append(...kids.filter((k) => k != null));
  return e;
};
const START = {
  face: { width: 0, jaw: 0, chin: 0, eye_size: 0, eye_gap: 0, nose_width: 0, nose_length: 0, mouth_width: 0, lip: 0, brow_height: 0, skin: "#c68e65", hair: "short", hair_texture: "straight", hair_colour: "#1d1714", beard: "none", glasses: false, confidence: 1, source: "sample" },
  body: { height_cm: 172, shoulder: 0, hip: 0, arm: 0, leg: 0, build: 0, confidence: 1, source: "sample" },
};
const WORDS = {
  width: "Face width", jaw: "Jaw", chin: "Chin", eye_size: "Eye size", eye_gap: "Eye distance", nose_width: "Nose width", nose_length: "Nose length", mouth_width: "Mouth width", lip: "Lips", brow_height: "Eyebrows",
  shoulder: "Shoulders", hip: "Hips", arm: "Arm length", leg: "Leg length", build: "Build",
  type: "Type", sleeve: "Sleeves", neck: "Neck", length: "Length", fit: "Fit",
};
const SKIN = ["#f1c9a5", "#e0ac85", "#c68e65", "#a9714b", "#8d5a3b", "#643d28"], HAIR = ["#1d1714", "#3a261b", "#6b4229", "#a8703c", "#8c8c8c", "#e8e4dc"];
const label = (v) => v[0].toUpperCase() + v.slice(1).replace("-", " ");

let status, stage, you = START, wardrobe = [], wearing = null;

// ---- talking to the server ----
async function api(path, form) {
  let r;
  try { r = await fetch(path, form ? { method: "POST", body: form } : undefined); } catch { throw new Error("The server can't be reached. Check that it is running, then try again."); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : "This didn't work. Check the photo and try again.");
  return j;
}
const form = (o) => { const f = new FormData(); for (const [k, v] of Object.entries(o)) if (v != null) f.append(k, v); return f; };
const wait = (text) => { const w = $("#wait"); w.hidden = !text; w.textContent = text ?? ""; };

// ---- drawing ----
let timer, queued;
function redraw(draft = false) {
  queued = queued === false ? false : draft;
  clearTimeout(timer);
  timer = setTimeout(() => {
    const d = queued; queued = undefined;
    stage.setHeight(you.body.height_cm);
    stage.avatar.setPerson(you.face, you.body, d);
    if (stage.shot) stage.view(stage.shot, true);
  }, draft ? 30 : 0);
}
const saveYou = () => keep("you", you);

async function wear(id) {
  const item = wardrobe.find((w) => w.id === id) ?? null;
  wearing = item?.id ?? null; keep("wearing", wearing);
  if (item) {
    const t = await new THREE.TextureLoader().loadAsync(item.atlas);
    t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
    if (wearing !== item.id) return;
    stage.avatar.wear(item.garment, t);
  } else stage.avatar.wear(null, null);
  drawClothes();
}

// ---- small controls ----
let uid = 0;
function slider(kind, key) {
  const id = `c${uid++}`, body = kind === "body" && key === "height_cm";
  const i = el("input", { type: "range", id, min: body ? 120 : -1, max: body ? 220 : 1, step: body ? 1 : 0.05, value: you[kind][key] });
  const set = (draft) => { you[kind][key] = Number(i.value); you[kind].source = "user"; redraw(draft); if (!draft) saveYou(); };
  i.oninput = () => set(true); i.onchange = () => set(false);
  return el("div", { className: "row" }, el("label", { htmlFor: id, textContent: WORDS[key] }), i);
}
function choice(text, names, value, change) {
  const id = `c${uid++}`, s = el("select", { id }, ...names.map((n) => el("option", { value: n, textContent: label(n), selected: n === value })));
  s.onchange = () => change(s.value);
  return el("div", { className: "row" }, el("label", { htmlFor: id, textContent: text }), s);
}
function tick(text, value, change) {
  const id = `c${uid++}`, c = el("input", { type: "checkbox", id, checked: value });
  c.onchange = () => change(c.checked);
  return el("div", { className: "row" }, el("label", { htmlFor: id, textContent: text }), c);
}
function tones(text, list, key) {
  const box = el("div", { className: "tones", data: { role: "group", "aria-label": text } });
  const pick = el("input", { type: "color", value: you.face[key], title: `Any ${text.toLowerCase()}`, data: { "aria-label": `Any ${text.toLowerCase()}` } });
  const set = (v) => { setFace(key, v); pick.value = v; for (const b of box.querySelectorAll("button")) b.setAttribute("aria-pressed", b.value === v); };
  list.forEach((c, i) => { const b = el("button", { type: "button", value: c, data: { "aria-label": `${text} ${i + 1}`, "aria-pressed": c === you.face[key] } }); b.style.background = c; b.onclick = () => set(c); box.append(b); });
  pick.onchange = () => set(pick.value);
  box.append(pick);
  return el("div", { className: "row" }, el("span", { textContent: text }), box);
}
const setFace = (k, v) => { you.face[k] = v; you.face.source = "user"; redraw(); saveYou(); };

async function fetchPhoto(kind, name) {
  const r = await fetch(`/api/test-photos/${kind}/${encodeURIComponent(name)}`);
  if (!r.ok) throw new Error("Couldn't load that test photo.");
  const b = await r.blob();
  return new File([b], name, { type: b.type || "image/jpeg" });
}
function quickLabel(name) {
  const base = name.replace(/\.(jpe?g|png|webp)$/i, "");
  const parts = base.split("_");
  if ((parts[0] === "garment" || parts[0] === "person") && parts.length > 2) return label(parts.slice(2).join("-"));
  return label(parts.join(" "));
}
function quickGrid(items) {
  return el("div", { className: "quick-grid" }, ...items.map(({ kind, name, text: customText, off, click }) => {
    const text = customText ?? quickLabel(name);
    const b = el("button", { type: "button", disabled: !!off, data: { "aria-label": `Load ${text}` } }, el("span", { textContent: text }));
    b.style.backgroundImage = `url(/api/test-photos/${kind}/${encodeURIComponent(name)})`;
    b.onclick = click;
    return b;
  }));
}

const previewUrls = new WeakMap();
const previewUrl = (f) => {
  if (!f) return null;
  if (!previewUrls.has(f)) previewUrls.set(f, URL.createObjectURL(f));
  return previewUrls.get(f);
};

function photo(title, hint, off, got, initialFile = null) {
  const i = el("input", { type: "file", accept: "image/jpeg,image/png,image/webp", disabled: off }), name = el("span", { textContent: title });
  const small = el("small", { textContent: hint });
  const l = el("label", { className: off ? "off" : "" }, name, small, i);
  const show = (f) => { l.style.backgroundImage = `url(${previewUrl(f)})`; l.classList.add("full"); small.hidden = true; };
  if (initialFile) show(initialFile);
  const take = (f) => { if (!f || off) return; show(f); got(f); };
  i.onchange = () => take(i.files[0]);
  l.ondragover = (e) => { e.preventDefault(); l.classList.add("over"); };
  l.ondragleave = () => l.classList.remove("over");
  l.ondrop = (e) => { e.preventDefault(); l.classList.remove("over"); take(e.dataTransfer.files[0]); };
  return l;
}

// ---- You ----
const youPicks = { face: null, body: null };
function drawYou(note = null, isErr = false) {
  const box = $("#you"), r = status.rules.face, m = status.models, msg = el("p", { className: "note", data: { role: "status" } });
  const say = (t, bad) => { msg.textContent = t; msg.classList.toggle("error", !!bad); };
  const read = async (kind, f) => {
    youPicks[kind] = f;
    wait(kind === "face" ? "Reading your face" : "Reading your body"); say("");
    try {
      you[kind] = await api(`/api/${kind}`, form(kind === "face" ? { photo: f } : { photo: f, height_cm: you.body.height_cm }));
      saveYou(); redraw(); drawYou(kind === "face" ? "Face updated from photo." : "Body updated from photo."); setView(kind === "face" ? "face" : "front");
    } catch (e) { drawYou(e.message, true); } finally { wait(); }
  };
  const loadPerson = async (p) => {
    wait(`Loading ${p.label}`); say("");
    try {
      const [ff, bf] = await Promise.all([fetchPhoto("faces", p.face), fetchPhoto("bodies", p.body)]);
      youPicks.face = ff; youPicks.body = bf;
      drawYou(`Reading ${p.label}...`);
      const [faceOut, bodyOut] = await Promise.all([
        m.face ? api("/api/face", form({ photo: ff })) : null,
        m.body ? api("/api/body", form({ photo: bf, height_cm: you.body.height_cm })) : null,
      ]);
      if (faceOut) you.face = faceOut;
      if (bodyOut) you.body = bodyOut;
      saveYou(); redraw(); drawYou(`${p.label} loaded (matched face and body).`); setView("front");
    } catch (e) { drawYou(e.message, true); } finally { wait(); }
  };
  if (note != null) say(note, isErr);
  else if (!m.face && !m.body) say("The photo readers are still being trained. Until then, set your avatar with the controls below.");
  else say("Photos are read once and not kept.");
  const h = el("input", { type: "number", min: 120, max: 220, value: Math.round(you.body.height_cm), id: "height", inputMode: "numeric" });
  h.onchange = () => { h.value = Math.min(220, Math.max(120, Number(h.value) || 172)); you.body.height_cm = Number(h.value); redraw(); saveYou(); };
  const again = el("button", { type: "button", className: "plain", textContent: "Start over" });
  again.onclick = () => { you = structuredClone(START); youPicks.face = youPicks.body = null; saveYou(); redraw(); drawYou(); };
  const people = status.test_photos?.people ?? [];
  const quickPeople = people.length ? [el("div", { className: "quick" }, el("p", { className: "quick-title", textContent: "Quick test (matched face + body)" }), quickGrid(people.map((p) => ({
    kind: "bodies", name: p.body, text: p.label, off: !(m.face || m.body),
    click: () => loadPerson(p),
  }))))] : [];
  box.replaceChildren(
    el("h2", { textContent: "Your photos" }),
    el("div", { className: "drop" }, photo("Face", "Front, good light", !m.face, (f) => read("face", f), youPicks.face), photo("Full body", "Front, head to toe", !m.body, (f) => read("body", f), youPicks.body)),
    ...quickPeople,
    msg,
    el("h2", { textContent: "Body" }),
    el("div", { className: "row" }, el("label", { htmlFor: "height", textContent: "Height in cm" }), h),
    ...["shoulder", "hip", "arm", "leg", "build"].map((k) => slider("body", k)),
    el("h2", { textContent: "Hair and skin" }),
    tones("Skin", SKIN, "skin"), choice("Hair", r.hair.names, you.face.hair, (v) => setFace("hair", v)), choice("Hair type", r.hair_texture.names, you.face.hair_texture, (v) => setFace("hair_texture", v)),
    tones("Hair colour", HAIR, "hair_colour"), choice("Beard", r.beard.names, you.face.beard, (v) => setFace("beard", v)), tick("Glasses", you.face.glasses, (v) => setFace("glasses", v)),
    el("h2", { textContent: "Face" }),
    ...["width", "jaw", "chin", "eye_size", "eye_gap", "brow_height", "nose_width", "nose_length", "mouth_width", "lip"].map((k) => slider("face", k)),
    again);
}

// ---- Clothes ----
const picks = { front: null, back: null };
function drawClothes() {
  const box = $("#clothes"), r = status.rules.garment, item = wardrobe.find((w) => w.id === wearing), top = box.scrollTop;
  const rail = el("ul", { className: "rail" }, ...wardrobe.map((w, i) => {
    const b = el("button", { type: "button", data: { "aria-label": `${label(w.garment.type)} ${i + 1}`, "aria-pressed": w.id === wearing } });
    b.style.backgroundImage = `url(${w.thumb})`; b.onclick = () => wear(w.id === wearing ? null : w.id);
    return el("li", {}, b);
  }));
  const msg = el("p", { className: "note", data: { role: "status" } });
  const go = el("button", { type: "button", className: "go", textContent: "Try it on", disabled: !picks.front && !picks.back });
  const got = (k) => (f) => { picks[k] = f; go.disabled = false; };
  const tryGarment = async (frontFile, backFile = null) => {
    go.disabled = true; msg.textContent = ""; msg.classList.remove("error");
    wait(status.models.tryon && !(frontFile && backFile) ? "Making the side that isn't in the photo. This can take a few minutes" : "Cutting the garment");
    try {
      const g = await api("/api/garment", form({ front: frontFile, back: backFile }));
      picks.front = picks.back = null;
      await add(g);
      setView("front");
    } catch (e) { msg.textContent = e.message; msg.classList.add("error"); go.disabled = !picks.front && !picks.back; } finally { wait(); }
  };
  go.onclick = () => tryGarment(picks.front, picks.back);
  const quickGarments = status.test_photos?.garments ?? [];
  const quickClothes = quickGarments.length ? [el("div", { className: "quick" }, el("p", { className: "quick-title", textContent: "Quick test garments (loads into Front / Back)" }), quickGrid(quickGarments.map((g) => ({
    kind: "garments", name: g.front, text: g.label,
    click: async () => {
      try {
        picks.front = await fetchPhoto("garments", g.front);
        picks.back = g.back ? await fetchPhoto("garments", g.back) : null;
        drawClothes();
        const statusEl = $("#clothes [role=status]");
        statusEl.classList.remove("error");
        statusEl.textContent = g.back ? `Loaded ${g.label} into Front and Back. Click Try it on.` : `Loaded ${g.label} into Front. Click Try it on.`;
      } catch (e) { msg.textContent = e.message; msg.classList.add("error"); }
    },
  }))))] : [];
  const details = item ? [
    el("h2", { textContent: "This garment" }),
    item.garment.source === "user" && !item.checked ? el("p", { className: "note", textContent: "These are guesses from the outline. Correct what is wrong." }) : null,
    item.completed_by === "simple" ? el("p", { className: "note", textContent: "The other side is a mirrored copy, because you gave one photo." }) : null,
    ...["type", "sleeve", "neck", "length", "fit"].map((k) => choice(WORDS[k], r[k].names, item.garment[k], (v) => change(item, k, v))),
    tick("Collar", item.garment.collar, (v) => change(item, "collar", v)), remove(item)].filter(Boolean) : [];
  box.replaceChildren(
    el("h2", { textContent: "Your clothes" }), rail,
    wardrobe.length ? null : el("p", { className: "note", textContent: "Nothing here yet. Add a garment below." }), ...details,
    el("h2", { textContent: "Add a garment" }),
    el("div", { className: "drop" }, photo("Front", "Add a photo", false, got("front"), picks.front), photo("Back", "If you have one", false, got("back"), picks.back)),
    el("p", { className: "note", textContent: status.models.garment ? "One side is enough. Someone may be wearing it." : "One side is enough. Lay it flat on a plain background." }), go, msg, ...quickClothes);
  for (const n of [...box.childNodes]) if (n.nodeType === 3) n.remove();
  box.scrollTop = top;
}
function remove(item) {
  const b = el("button", { type: "button", className: "plain", textContent: "Remove garment" });
  b.onclick = () => { wardrobe = wardrobe.filter((w) => w !== item); keep("wardrobe", wardrobe); wear(null); };
  return b;
}
async function change(item, key, value) {
  const garment = { ...item.garment, [key]: value, source: "user" };
  wait("Cutting it again");
  try {
    const p = await (await fetch(item.picture)).blob(), g = await api("/api/bake", form({ picture: p, garment: JSON.stringify(garment) }));
    Object.assign(item, { garment: g.garment, atlas: g.atlas, checked: true });
    keep("wardrobe", wardrobe); await wear(item.id);
  } catch (e) { drawClothes(); $("#clothes [role=status]").textContent = e.message; } finally { wait(); }
}
async function thumb(src) {
  const i = new Image(); i.src = src; await i.decode();
  const c = el("canvas", { width: 192, height: 192 }); c.getContext("2d").drawImage(i, 0, 0, i.width / 2, i.height, 0, 0, 192, 192);
  return c.toDataURL("image/png");
}
async function add(g, quiet = false) {
  const item = { id: crypto.randomUUID?.() ?? String(Date.now() + Math.random()), ...g, thumb: await thumb(g.picture) };
  wardrobe.push(item); await keep("wardrobe", wardrobe);
  if (!quiet) await wear(item.id);
  return item;
}

// ---- view and tabs ----
function setView(v) {
  for (const b of document.querySelectorAll("[data-view]")) b.setAttribute("aria-pressed", b.dataset.view === v);
  stage.spin(v === "back" ? Math.PI : 0); stage.view(v === "face" ? "face" : "full");
}
function setTab(name) {
  for (const n of ["you", "clothes"]) { $(`#tab-${n}`).setAttribute("aria-selected", n === name); $(`#tab-${n}`).tabIndex = n === name ? 0 : -1; $(`#${n}`).hidden = n !== name; }
  keep("tab", name);
}

async function start() {
  wait("Getting your fitting room ready");
  try {
    status = await api("/api/status");
    stage = new Stage($("#view"));
  } catch (e) { wait(e.message.includes("WebGL") ? "Your browser can't draw 3D. Turn on hardware acceleration or try another browser." : e.message); return; }
  await document.fonts.ready;
  [you, wardrobe, wearing] = [await load("you", structuredClone(START)), await load("wardrobe", null), await load("wearing", null)];
  if (!wardrobe) {
    wardrobe = [];
    for (const n of status.samples) { const it = await add(await api(`/api/sample/${n}`), true); wearing ??= it.id; }
  }
  stage.setHeight(you.body.height_cm); stage.avatar.setPerson(you.face, you.body);
  stage.size(); drawYou(); drawClothes(); setTab(await load("tab", "you"));
  for (const b of document.querySelectorAll("[data-view]")) b.onclick = () => setView(b.dataset.view);
  for (const n of ["you", "clothes"]) $(`#tab-${n}`).onclick = () => setTab(n);
  $(".tabs").onkeydown = (e) => { if (e.key === "ArrowRight" || e.key === "ArrowLeft") { const o = $("#you").hidden ? "you" : "clothes"; setTab(o); $(`#tab-${o}`).focus(); } };
  $("#save").onclick = () => { stage.draw(0); el("a", { href: $("#view").toDataURL("image/png"), download: "my-avatar.png" }).click(); };
  await wear(wearing); wait(); stage.start(); document.body.dataset.ready = "yes";
}
start();
