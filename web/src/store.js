// Everything is kept in this browser only.
const NAME = "divuze", BOX = "things";
const open = () => new Promise((ok, no) => {
  const r = indexedDB.open(NAME, 1);
  r.onupgradeneeded = () => r.result.createObjectStore(BOX);
  r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error);
});
const run = async (mode, fn) => {
  const db = await open();
  return new Promise((ok, no) => {
    const t = db.transaction(BOX, mode), r = fn(t.objectStore(BOX));
    t.oncomplete = () => { db.close(); ok(r.result); }; t.onerror = t.onabort = () => { db.close(); no(t.error); };
  });
};
export const load = async (key, other) => { try { return (await run("readonly", (s) => s.get(key))) ?? other; } catch { return other; } };
export const keep = async (key, value) => { try { await run("readwrite", (s) => s.put(value, key)); return true; } catch { return false; } };
