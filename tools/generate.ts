import { mkdir, readFile, writeFile } from "node:fs/promises";
import { parseSeries, senateChart, sunspotChart } from "../portfolio/charts";
import { home } from "../portfolio/components";

await mkdir("assets/portfolio", { recursive: true });
const rows = parseSeries(await readFile("interactive/sunspots/data.js", "utf8"));
await Promise.all([
  writeFile("intro.md", home()),
  writeFile("assets/portfolio/sunspot-field.svg", sunspotChart(rows)),
  writeFile("assets/portfolio/senate-status.svg", senateChart()),
]);
console.log("Generated homepage and two source-backed figures.");
