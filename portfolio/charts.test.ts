import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { parseSeries, sunspotChart } from "./charts";
import { escapeHtml } from "./components";

describe("source-backed chart", () => {
  const rows = parseSeries(readFileSync("interactive/sunspots/data.js", "utf8"));
  test("preserves the historical/forecast boundary and negative interval", () => {
    expect(rows.filter((row) => row.low === undefined)).toHaveLength(60);
    expect(rows[59].month).toBe("2019-12");
    expect(rows[60].month).toBe("2020-01");
    expect(rows[83].low).toBe(-83.56);
    expect(sunspotChart(rows)).toContain("Negative lower bounds");
  });
  test("rejects malformed input rather than silently drawing substitute data", () => {
    expect(() => parseSeries("const series = [];")).toThrow();
    expect(() => parseSeries("export default [];")).toThrow();
  });
  test("content escaping protects text and quoted attributes", () => {
    expect(escapeHtml('<a title="x">&')).toBe("&lt;a title=&quot;x&quot;&gt;&amp;");
  });
});
