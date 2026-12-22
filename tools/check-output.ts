import assert from "node:assert/strict";
import { existsSync, statSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { load } from "cheerio";
import { projects } from "../portfolio/content";

const root = resolve("_build/html");
const rawBase = process.env.BASE_URL ?? "/My_DS_Portfolio";
const base = rawBase === "/" ? "" : rawBase.replace(/\/+$/, "");
const origin = new URL(process.env.SITE_ORIGIN ?? "https://kent0625.github.io").origin;
const home = load(await readFile(resolve(root, "index.html"), "utf8"));

assert.equal(home(".pf-home").length, 1, "Homepage must be rendered in production HTML");
assert.equal(home("h1").length, 1, "The document must have one primary heading");
const ids = home("[id]")
  .map((_, element) => home(element).attr("id"))
  .get();
assert.equal(ids.length, new Set(ids).size, "Duplicate homepage IDs");
assert.equal(home(".pf-project").length + home(".pf-forecast-summary").length, 5);
assert.equal(home(".pf-discipline").length, 6, "MyST dropped component styling hooks");
assert.equal(home(".pf-limit").length, 5, "All five limitations must retain their styling");
for (const project of projects) {
  assert.ok(home(".pf-home").text().includes(project.title), `Missing ${project.title}`);
  assert.ok(
    home(".pf-home").text().includes(project.limitation),
    `Missing limit for ${project.id}`,
  );
}
assert.ok(home('meta[name="description"]').attr("content"), "Missing description");
assert.ok(home("title").text().includes("Kent"), "Missing page identity");
assert.equal(
  home('link[rel="canonical"]').attr("href"),
  `${origin}${base}/`,
  "Canonical must identify the actual portfolio deployment",
);
assert.ok(
  home('meta[property="og:image"]').attr("content")?.startsWith("https://"),
  "Social image URL must be absolute",
);
assert.equal(home('meta[name="twitter:card"]').attr("content"), "summary_large_image");
assert.ok(!home(".pf-home").text().includes("0% Hallucinations"));
assert.ok(!home(".bento-grid,.ticker-track,.stats-grid").length, "Old homepage chrome remains");
assert.equal(home(".pf-home img:not([alt])").length, 0, "Figure alternatives missing");
assert.ok(home(".pf-home img").length >= 4, "Expected source-backed figures");

const pages = (await readdir(root, { recursive: true }))
  .map((file) => file.replaceAll("\\", "/"))
  .filter(
    (file) =>
      file.endsWith(".html") &&
      !file.startsWith("_") &&
      !file.startsWith("interactive/") &&
      file !== "404.html",
  )
  .sort();
assert.ok(pages.length >= 26, "Expected all portfolio and research pages");
const sitemap = await readFile(resolve(root, "sitemap.xml"), "utf8");
const checked = new Set<string>();
let localLinks = 0;
let localAssets = 0;

function isFile(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

function outputCandidates(pathname: string): string[] {
  const relative = decodeURIComponent(pathname).replace(/^\/+/, "");
  const target = resolve(root, relative);
  if (relative === "") return [resolve(root, "index.html")];
  return [target, `${target}.html`, resolve(target, "index.html")];
}

for (const page of pages) {
  const html = await readFile(join(root, page), "utf8");
  const $ = load(html);
  const route = page === "index.html" ? "/" : `/${page.replace(/\/index\.html$|\.html$/g, "")}`;
  const canonical = `${origin}${base}${route}`;
  assert.equal(
    $('link[rel="canonical"]').attr("href"),
    canonical,
    `${page}: missing or incorrect canonical`,
  );
  assert.ok(sitemap.includes(canonical), `${page}: missing from sitemap`);
  assert.ok(!html.includes(`${base}${base}/`), `${page}: duplicated deployment base path`);
  assert.equal(
    $(".myst-top-nav a")
      .filter((_, element) => $(element).text().trim() === "Work")
      .attr("href"),
    `${base}/index.html`,
    `${page}: Work nav must target the portfolio index`,
  );
  assert.equal($("img:not([alt])").length, 0, `${page}: image missing alternative text`);

  for (const element of $("a[href],img[src],iframe[src],link[rel=stylesheet][href]").toArray()) {
    const value = $(element).attr("href") ?? $(element).attr("src") ?? "";
    if (!value || /^(https?:|mailto:|tel:|data:|javascript:)/i.test(value)) continue;
    if (value.startsWith("#")) {
      const id = value.slice(1);
      if (id) assert.ok($(`[id="${id}"]`).length, `${page}: missing anchor ${value}`);
      continue;
    }
    const url = new URL(value, `${origin}${base}${route.endsWith("/") ? route : `${route}/`}`);
    let pathname = url.pathname;
    if (base && pathname === base) pathname = "/";
    else if (base && pathname.startsWith(`${base}/`)) pathname = pathname.slice(base.length);
    const candidates = outputCandidates(pathname);
    assert.ok(
      candidates.some(isFile),
      `${page}: emitted link or asset missing: ${value} (${pathname})`,
    );
    if (element.tagName === "a") localLinks++;
    else localAssets++;
    checked.add(value);
  }
}

const preserved = [
  "sunspot-forecast",
  "life-of-a-bill",
  "smartrip-cdo",
  "weight-space-programming",
  "eeye-case-study",
  "eeye-proposal",
  "eeye-data",
  "eeye-design",
  "eeye-results",
  "eeye-part3",
  "research-review",
  "from-farm-to-cup",
  "us-diabetes-3d-choropleth",
  "lab-task-1",
  "lab-task-2",
  "lab-task-3",
  "lab-task-4",
  "lab-task-5",
  "lab-task-6",
  "lecture-task-1",
  "laboratory-exercise-1",
  "cnn-schedules",
  "tweet-exploration",
  "research",
  "about",
];
for (const slug of preserved) {
  assert.ok(
    existsSync(resolve(root, slug, "index.html")) || existsSync(resolve(root, `${slug}.html`)),
    `Existing route missing: ${slug}`,
  );
}
assert.ok(existsSync(resolve(root, "interactive/sunspots/index.html")));
assert.ok(existsSync(resolve(root, "sitemap.xml")));
assert.ok(existsSync(resolve(root, "robots.txt")));
assert.equal(
  await readFile(resolve(root, "interactive/sunspots/data.js"), "utf8"),
  await readFile("interactive/sunspots/data.js", "utf8"),
  "Interactive data changed during packaging",
);
console.log(
  `PASS: five studies, limitations, ${pages.length} pages, ${localLinks} links, ${localAssets} assets, ${preserved.length} preserved routes, and interactive data parity.`,
);
console.log("Browser layout, keyboard behavior, and visual acceptance are separate checks.");
