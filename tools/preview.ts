import { resolve, sep } from "node:path";

const root = resolve("_build/html");
const rawBase = process.env.BASE_URL ?? "/My_DS_Portfolio";
const base = rawBase === "/" ? "" : rawBase.replace(/\/+$/, "");
const server = Bun.serve({
  hostname: "127.0.0.1",
  port: Number(process.env.PORT ?? 4173),
  async fetch(request) {
    const url = new URL(request.url);
    if (url.pathname === "/" && base) return Response.redirect(`${base}/`, 302);
    if (base && url.pathname !== base && !url.pathname.startsWith(`${base}/`))
      return new Response("Not found", { status: 404 });
    let pathname: string;
    try {
      pathname = decodeURIComponent(url.pathname.slice(base.length));
    } catch {
      return new Response("Bad request", { status: 400 });
    }
    const target = resolve(root, `.${pathname || "/"}`);
    if (target !== root && !target.startsWith(`${root}${sep}`))
      return new Response("Not found", { status: 404 });
    for (const candidate of [target, `${target}.html`, resolve(target, "index.html")]) {
      const file = Bun.file(candidate);
      if ((await file.exists()) && file.size > 0) {
        try {
          return new Response(await file.arrayBuffer(), {
            headers: { "Content-Type": file.type, "Cache-Control": "no-store" },
          });
        } catch {
          // A directory can exist; try its index document next.
        }
      }
    }
    return new Response("Not found", { status: 404 });
  },
});
console.log(`Portfolio preview: ${server.url.origin}${base}/`);
