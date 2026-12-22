# Kent John Macalam — Data Science Portfolio

An evidence-led portfolio built with MyST Markdown. The homepage features sunspot forecasting, E-Eye, Senate bill modeling, SmartTripCDO, and weight-space programming. Existing reports and laboratory notebooks remain available in the research archive.

- **This repository's deployment:** https://kent0625.github.io/My_DS_Portfolio/
- **Separate primary portfolio:** https://portfolio-two-black-84.vercel.app/

The Vercel URL was found in the existing portfolio content. This repository's inspected workflow deploys to GitHub Pages; no Vercel connection or settings were changed.

## Local development

Requirements: Bun and Node.js 22.

```sh
bun install --frozen-lockfile
bun run typecheck
bun run lint
bun test
bun run build
bun run preview
```

The production-style preview serves at `http://127.0.0.1:4173/My_DS_Portfolio/`. `PORT` can override the preview port.

The build defaults to `BASE_URL=/My_DS_Portfolio` and `SITE_ORIGIN=https://kent0625.github.io`. Set both explicitly when building for a different deployment, and use the same `BASE_URL` for preview. The inherited sunspot explorer embeds the GitHub Pages repository path.

## Where to edit

| Path | Purpose |
| --- | --- |
| `portfolio/content.ts` | Typed project summaries with findings, limitations, and source pointers |
| `portfolio/components.ts` | Reusable MyST-compatible homepage components |
| `portfolio/charts.ts` | Source-backed sunspot and Senate graphics |
| `portfolio/SOURCES.md` | Claim and artifact provenance |
| `assets/portfolio.css` | Responsive typography, layout, focus, and reduced-motion rules |
| `intro.md` | Generated homepage; edit the component/content sources instead |
| `projects/`, `final-project/`, `notebooks/` | Full reports and retained research |
| `research.md`, `about.md` | Research index and background |
| `myst.yml` | Authoritative MyST navigation and site configuration |
| `_toc.yml`, `_config.yml` | Retained legacy Jupyter Book configuration; not the active MyST build |

`bun run generate` regenerates the homepage and charts. There is no new client-side JavaScript dependency: the portfolio uses MyST's existing navigation and progressive HTML links.

## Verification

The production build cleans `_build/html`, regenerates the homepage and charts, runs MyST in strict mode, and then runs `tools/check-output.ts` against every emitted portfolio page. It checks the five selected studies, limitations, styling hooks, headings and IDs, all local links and assets, image alternatives, canonical/social metadata, sitemap coverage, retained routes, and interactive-data packaging.

Unit checks protect figure-source parsing and HTML escaping. They do not execute model training or establish model accuracy.

**Browser acceptance is separate:** review at 390px, 768px, and 1440px, with keyboard navigation, reduced motion, loaded fonts, readable figures, and no horizontal page overflow. Browser verification was unavailable in the build environment; command-line checks do not claim visual or interaction acceptance.

## Publishing

The existing GitHub Pages workflow still runs on `main`, derives `BASE_URL` and `SITE_ORIGIN` from the repository, and uploads `_build/html`. It now installs pinned tooling and runs typecheck, lint, tests, and the build before the same upload/deploy steps.

The redesign is live at https://kent0625.github.io/My_DS_Portfolio/. The separate Vercel application was not modified.
