import { escapeHtml } from "./components";

export interface Observation {
  month: string;
  value: number;
  low?: number;
  high?: number;
}

export function parseSeries(source: string): Observation[] {
  const match = source.match(/const series = (\[[\s\S]*\]);/);
  if (!match) throw new Error("Missing documented sunspot data array");
  const rows: Observation[] = JSON.parse(match[1]);
  if (
    rows.length !== 84 ||
    rows.some(
      (row) =>
        !/^\d{4}-\d{2}$/.test(row.month) ||
        !Number.isFinite(row.value) ||
        (row.low !== undefined && (!Number.isFinite(row.low) || !Number.isFinite(row.high))),
    )
  ) {
    throw new Error("Unexpected sunspot schema; review the source before redrawing");
  }
  return rows;
}

export function sunspotChart(rows: Observation[]): string {
  const x = (i: number) => 65 + (i / (rows.length - 1)) * 1095;
  const y = (value: number) => 195 - value * 1.45;
  const point = (value: number, i: number) => `${x(i).toFixed(2)},${y(value).toFixed(2)}`;
  const observed = rows.slice(0, 60).map((row, i) => point(row.value, i));
  const future = rows.slice(60);
  const forecast = future.map((row, i) => point(row.value, i + 60));
  const band = [
    ...future.map((row, i) => point(row.high ?? row.value, i + 60)),
    ...future.map((row, i) => point(row.low ?? row.value, i + 60)).reverse(),
  ];
  const lines = [100, 50, 0, -50, -100]
    .map(
      (value) =>
        `<line x1="65" y1="${y(value)}" x2="1160" y2="${y(value)}" stroke="#294554" ${value === 0 ? "" : 'stroke-dasharray="2 6"'} /><text x="45" y="${y(value) + 5}" text-anchor="end">${value}</text>`,
    )
    .join("");
  const years = [0, 12, 24, 36, 48, 60, 72]
    .map((i) => `<text x="${x(i)}" y="384">${escapeHtml(rows[i].month.slice(0, 4))}</text>`)
    .join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 420" role="img" aria-labelledby="title desc">
<title id="title">Sunspot observations and ARIMA outlook</title>
<desc id="desc">Observed monthly counts from 2015 to 2019; a separate 2020–2021 forecast with a widening 95 percent prediction interval. Negative lower bounds reveal a limitation of the model. Data: interactive/sunspots/data.js.</desc>
<g font-family="Verdana, sans-serif" font-size="15" fill="#b6c9d0">${lines}${years}
<text x="65" y="22">Monthly mean sunspot number</text>
<polygon points="${band.join(" ")}" fill="#e1b96b" fill-opacity=".18" />
<polyline points="${observed.join(" ")}" fill="none" stroke="#62dbb0" stroke-width="3" stroke-linejoin="round" />
<polyline points="${forecast.join(" ")}" fill="none" stroke="#e1b96b" stroke-width="3" stroke-dasharray="8 6" />
<line x1="${x(60)}" y1="38" x2="${x(60)}" y2="350" stroke="#708b97" stroke-dasharray="4 6" />
<text x="${x(60) + 14}" y="38" fill="#e1b96b">Forecast begins</text>
<circle cx="${x(0)}" cy="${y(rows[0].value)}" r="5" fill="#62dbb0" />
<text x="${x(13)}" y="80" fill="#eef5f3">Observations</text>
<text x="1000" y="110" fill="#e1b96b">Widening uncertainty</text>
</g></svg>`;
}

export function senateChart(): string {
  const rows = [
    ["First Reading", 92.8],
    ["Second Reading", 2.75],
    ["Approved", 4.45],
  ] as const;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420" role="img" aria-labelledby="title desc">
<title id="title">Most bills remain at First Reading</title>
<desc id="desc">Reported historical proportions: First Reading 92.8%, Second Reading 2.75%, Approved 4.45%. Source: ML_FINAL_PROJECT README. These are not model scores.</desc>
<rect width="760" height="420" fill="#f1f5f4"/>
<g font-family="Verdana, sans-serif" fill="#15323e">
<text x="40" y="47" font-size="20">Where the bills ended up</text>
<text x="40" y="75" font-size="14" fill="#52676c">Historical status distribution / 15th–18th Congresses</text>
${rows
  .map(
    ([label, value], i) =>
      `<text x="40" y="${126 + i * 85}" font-size="17">${label}</text><text x="716" y="${126 + i * 85}" font-size="18" text-anchor="end">${value}%</text><rect x="40" y="${140 + i * 85}" width="676" height="16" rx="2" fill="#dce5e1"/><rect x="40" y="${140 + i * 85}" width="${(value / 100) * 676}" height="16" rx="2" fill="${i === 0 ? "#087b59" : "#496d80"}"/>`,
  )
  .join("")}
<text x="40" y="382" font-size="14" fill="#52676c">Dataset proportions, not prediction accuracy.</text>
</g></svg>`;
}
