# Evidence-led portfolio redesign

## Ideal State

### L3
Readers understand Kent's applied data-science judgment through real experiments, legible visual evidence, and candid limitations.

### L2
A plot-led portfolio with five selected studies and a deeper research archive.

- Feature sunspot forecasting, E-Eye, Senate bill modeling, SmartTripCDO, and weight-space programming.
- Keep claims traceable to notebooks, saved results, or explicitly identified project documentation.
- Use restrained navy, white, and green with readable typography and purposeful interaction.
- Preserve existing research URLs, artifacts, GitHub Pages, and the separate Vercel link.

Direction approved in conversation; reference: https://bfcm.adyen.com/.

## Criteria and probes

| ID | Outcome | Probe |
| --- | --- | --- |
| ISC-1 | The homepage features exactly the five selected studies. | Generated-output content check |
| ISC-2 | Every selected study presents its problem, approach, validation limits, and artifact links. | Content model validation and source ledger |
| ISC-3 | No unsupported universal hallucination or clinical-effectiveness claim is promoted. | Content check; evidence review |
| ISC-4 | Existing case-study, notebook, and interactive routes remain in the production output. | Output route/link check |
| ISC-5 | New tooling passes typecheck and lint; MyST production build succeeds. | Package scripts |
| ISC-6 | Homepage and case studies are usable at desktop/mobile widths, by keyboard, and with reduced motion. | Interceptor captures and interaction checks; deferred if unavailable |
| ISC-7 | Homepage metadata, image descriptions, and figure alternatives exist in emitted HTML. | Output HTML checks |
| ISC-8 | Deployment retains GitHub Pages artifact directory and repository base path. | Workflow/config diff and output checks |

## Anti-criteria

No bento grid, technology marquee, animated metric counters, decorative gradient/glass effects, fabricated results, raw private datasets, or removal of unrelated research.

## Implementation

MyST book theme remains the publishing platform. Typed content and reusable build-time components generate the homepage. Scoped CSS provides the visual system. Research remains in Markdown and notebooks.

## Status

Implemented, pushed to `main`, and deployed to GitHub Pages on 2026-12-22 (workflow run [50936958156](https://github.com/Kent0625/My_DS_Portfolio/actions/runs/50936958156)). No Vercel settings were changed.

## Verification

- `bun run typecheck`: pass.

- `bun run lint`: pass (9 files).

- `bun test`: 3 tests pass, 8 assertions.

- `bun run build`: pass in MyST strict mode; 26 pages, 532 local links, 92 local assets, 25 preserved routes, and interactive sunspot data byte parity.

- Production-style preview: HTTP 200 for `/`, `/My_DS_Portfolio/`, `/about`, `/research`, `/sunspot-forecast`, the sunspot explorer, `sitemap.xml`, and the résumé PDF.

- Live GitHub Pages deployment: HTTP 200 for the homepage, all five study routes, about, research, the interactive sunspot explorer, theme CSS, all homepage images and local links, sitemap, and robots. The live homepage shows the generated design, five study links, and no legacy bento chrome.

- Key external targets returned HTTP 200/206: GitHub source repositories, Hugging Face demos, résumé raw file, Vercel portfolio, and the current GitHub Pages site. LinkedIn returned a bot-challenge status (999), so its public rendering was not verified.

- The emitted nav résumé link was found to duplicate the deployment base (`/My_DS_Portfolio/My_DS_Portfolio/...`), fixed, and covered by the full-site link check.

- The emitted “Work” nav link followed the current page on About and Research. It now targets `/index.html`, and the output check asserts that target on every page.

## Remaining gap

ISC-6 is not verified. No Interceptor-capable browser tool was available in this environment, so width checks at 390/768/1440 px, keyboard traversal, computed layout, font loading, and visual acceptance remain unverified. Command-line HTML/CSS checks are not a substitute for browser acceptance.
