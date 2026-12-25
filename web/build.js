import { build, context } from "esbuild";
import { cpSync, mkdirSync, watch } from "node:fs";
const out = new URL("../avatar/static/", import.meta.url).pathname;
const opts = {
  entryPoints: ["src/main.js", "src/style.css"], bundle: true, minify: true, format: "esm", outdir: out,
  loader: { ".woff2": "file" }, assetNames: "[name]", target: "es2022", logLevel: "info",
};
const copyHtml = () => cpSync("src/index.html", out + "index.html");
mkdirSync(out, { recursive: true });
copyHtml();
if (process.argv.includes("--watch")) {
  const ctx = await context(opts);
  await ctx.watch();
  watch("src/index.html", copyHtml);
  console.log("[web] watching src/ for changes...");
} else {
  await build(opts);
}
