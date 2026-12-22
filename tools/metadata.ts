import { readdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { load } from "cheerio";
import { escapeHtml } from "../portfolio/components";

/** MyST emits relative social-image URLs; crawlers need the public absolute URL.
 * Add metadata to the static output without changing the application's markup. */
export async function finalizeMetadata(rawBase: string): Promise<void> {
  const base = rawBase === "/" ? "" : rawBase.replace(/\/+$/, "");
  const origin = new URL(process.env.SITE_ORIGIN ?? "https://kent0625.github.io");
  if (origin.protocol !== "https:" && origin.protocol !== "http:")
    throw new Error("SITE_ORIGIN must use HTTP or HTTPS");
  if (origin.username || origin.password || origin.pathname !== "/" || origin.search || origin.hash)
    throw new Error("SITE_ORIGIN must be an origin without credentials, path, query, or fragment");
  const root = "_build/html";
  const files = (await readdir(root, { recursive: true }))
    .map((file) => file.replaceAll("\\", "/"))
    .filter(
      (file) =>
        file.endsWith(".html") &&
        !file.startsWith("_") &&
        !file.startsWith("interactive/") &&
        file !== "404.html",
    );
  const urls: string[] = [];
  for (const file of files) {
    const path = join(root, file);
    let html = await readFile(path, "utf8");
    const $ = load(html);
    const route = file === "index.html" ? "/" : `/${file.replace(/\/index\.html$|\.html$/g, "")}`;
    const canonical = `${origin.origin}${base}${route}`;
    urls.push(canonical);
    const image = $('meta[property="og:image"]').attr("content");
    if (image) {
      const absolute = new URL(image, `${origin.origin}${base}/`).href;
      html = html.replace(
        /(<meta (?:property="og:image"|name="image") content=")[^"]*(")/g,
        `$1${escapeHtml(absolute)}$2`,
      );
    }
    const additions = [
      `<link rel="canonical" href="${escapeHtml(canonical)}"/>`,
      `<meta property="og:url" content="${escapeHtml(canonical)}"/>`,
      '<meta property="og:type" content="website"/>',
      '<meta name="twitter:card" content="summary_large_image"/>',
    ];
    html = html.replace("</head>", `${additions.join("")}</head>`);
    await writeFile(path, html);
  }
  const sitemap = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${urls.map((url) => `<url><loc>${escapeHtml(url)}</loc></url>`).join("")}</urlset>\n`;
  await writeFile(join(root, "sitemap.xml"), sitemap);
  await writeFile(
    join(root, "robots.txt"),
    `User-agent: *\nAllow: /\nSitemap: ${origin.origin}${base}/sitemap.xml\n`,
  );
  console.log(`Finalized canonical and social metadata for ${files.length} documents.`);
}
