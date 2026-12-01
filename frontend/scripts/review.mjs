import { strict as assert } from 'node:assert';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import AxeBuilder from '@axe-core/playwright';
import { chromium } from 'playwright';

const base = process.env.STANCEGRAPH_URL ?? 'http://127.0.0.1:8767';
const folder = process.env.STANCEGRAPH_REVIEW_DIR ?? fileURLToPath(new URL('../../work/production/review/', import.meta.url));
const browser = await chromium.launch({ executablePath: process.env.STANCEGRAPH_CHROME || undefined, headless: true });
const widths = {
  desktop: [1440, 1000], large: [1920, 1080], laptop: [1280, 800], mobile: [390, 844], tablet: [820, 950],
};
const routes = {
  research: ['/', 'Measuring what changes in political discourse.', '.hero-track'],
  overview: ['/studio/overview', 'Overview', '.measure-context .plain-meta'],
  graph: ['/studio/graph', 'Graph Explorer', '.graph-panel'],
  stance: ['/studio/stance', 'Stance Analysis', '.ordinal-panel'],
  measurement: ['/studio/measurement', 'Measurement Analysis', '.measure-bars'],
  evidence: ['/studio/evidence', 'Evidence', '.evidence-table'],
  laboratory: ['/studio/laboratory', 'Research Laboratory', '.run-counts'],
  experiments: ['/studio/experiments', 'Experiments', '.experiment-body'],
};
const audit = { browser: browser.version(), routes: [], interactions: [], fonts: [], performance: {}, viewports: widths };
const localPath = (size, name) => path.join(folder, 'screenshots', size, name + '.png');
async function capture(page, size, name, fullPage = false) {
  if (fullPage) await page.evaluate(() => { window.scrollTo({ top: 0, behavior: 'instant' }); });
  await page.screenshot({ path: localPath(size, name), fullPage, animations: 'disabled' });
}

async function open(page, screen, suffix = '') {
  const [url, title, condition] = routes[screen];
  const started = performance.now();
  await page.goto(base + url + suffix);
  await page.getByRole('heading', { name: title, level: 1 }).waitFor();
  if (!suffix) await page.locator(condition).first().waitFor();
  await page.evaluate(async () => {
    await document.fonts.ready;
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
  return performance.now() - started;
}
async function check(page, size, route, readyMs) {
  const extents = await page.evaluate(() => ({ view: innerWidth, page: document.documentElement.scrollWidth }));
  const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
  const issues = results.violations.map(v => ({ id: v.id, impact: v.impact, elements: v.nodes.map(e => e.target) }));
  audit.routes.push({ size, route, horizontalOverflow: extents.page - extents.view, readyMs: Math.round(readyMs), issues });
}
function checked(name) { audit.interactions.push(name); }

async function validateDesktop(page) {
  await open(page, 'research');
  audit.fonts = await page.evaluate(async () => Promise.all(
    ['500 42px "Source Serif 4"', '400 14px "IBM Plex Sans"', '400 14px "IBM Plex Mono"'].map(async query => ({
      query, loaded: (await document.fonts.load(query)).map(face => face.status), available: document.fonts.check(query),
    }))));
  assert.ok(audit.fonts.every(face => face.available && face.loaded.includes('loaded')));
  assert.equal(await page.evaluate(() => matchMedia('(prefers-reduced-motion: reduce)').matches), true);
  await page.keyboard.press('Tab');
  assert.match(await page.locator(':focus').innerText(), /Skip to research/);
  await page.keyboard.press('Enter');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'research-main');
  await page.getByRole('button', { name: 'Original frequency' }).click();
  await page.getByText('24 → 24 statements').waitFor();
  await page.getByRole('button', { name: 'Four times as often' }).click();
  await page.getByText('24 → 33 statements').waitFor();
  await page.getByText('View the six-method research figure').click();
  await page.locator('.original-figure img').evaluate(img => img.decode());
  checked('Keyboard skip, three local fonts, reduced motion and live public demonstration');

  await open(page, 'graph');
  const cell = page.locator('.matrix-cell').first();
  await cell.focus();
  await page.keyboard.press('Enter');
  await page.getByText(/matching records in this window/).waitFor();
  const shared = page.url();
  await page.reload();
  await page.getByText(/matching records in this window/).waitFor();
  assert.equal(page.url(), shared);
  await capture(page, 'desktop', 'graph-matrix-evidence');
  await check(page, 'desktop', 'matrix-evidence', 0);
  await page.getByRole('button', { name: 'Next actors' }).click();
  await page.getByText(/Actors 17–/).waitFor();
  await page.getByRole('button', { name: 'Next claims' }).click();
  await page.getByText(/Claims 8–/).waitFor();
  checked('Matrix pagination, keyboard evidence selection and shareable selection');
  await page.getByRole('button', { name: 'Network', exact: true }).click();
  await page.getByText(/98 nodes \/ 270 edges in window/).waitFor();
  await page.getByLabel('Claim', { exact: true }).selectOption('22 - war');
  await page.getByLabel('Inspect', { exact: true }).selectOption('actor:T Blair');
  await page.getByRole('complementary', { name: 'Evidence inspector' }).getByRole('heading', { name: 'T Blair' }).waitFor();
  await page.getByRole('button', { name: 'Zoom in' }).click();
  await page.getByRole('button', { name: 'Fit network' }).click();
  await capture(page, 'desktop', 'graph-selected-evidence');
  await page.getByRole('button', { name: 'Focus neighbourhood' }).click();
  await page.getByRole('button', { name: 'Expand by one hop' }).click();
  await page.getByRole('button', { name: 'Reset focus' }).click();
  await page.getByLabel('Graph mode').selectOption('actor_agreement');
  await page.getByRole('region', { name: 'Temporal graph' }).getByText('Actor agreement', { exact: true }).waitFor();
  await page.getByLabel('Graph mode').selectOption('actor_disagreement');
  await page.getByRole('region', { name: 'Temporal graph' }).getByText('Actor disagreement', { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Previous window' }).click();
  assert.notEqual(await page.getByLabel('Observation window').inputValue(), '2003-03-01');
  await page.getByRole('button', { name: 'List', exact: true }).click();
  await page.getByRole('table', { name: 'Nodes in the rendered subset' }).waitFor();
  checked('Multi-claim graph, claim/actor evidence, zoom/fit, focus expansion, alignment projections and previous window');

  await page.getByLabel('Dataset').selectOption('cjp');
  await page.getByRole('button', { name: 'Network', exact: true }).click();
  await page.getByRole('region', { name: 'Temporal graph' }).getByText('Heterogeneous', { exact: true }).waitFor();
  await capture(page, 'desktop', 'graph-heterogeneous');
  await page.getByRole('button', { name: 'Next window' }).click();
  assert.notEqual(await page.getByLabel('Observation window').inputValue(), 'all');
  await page.getByLabel('Observation window').selectOption('all');
  await page.getByLabel('Find actor, role, organization or claim').fill('Dipke');
  await page.getByRole('button', { name: 'Search', exact: true }).click();
  await page.getByLabel('Focus result').selectOption('person:dipke');
  await page.getByRole('heading', { name: 'Abhijeet Dipke' }).waitFor();
  await capture(page, 'desktop', 'graph-role-evidence');
  await page.getByLabel('Graph mode').selectOption('operational');
  await page.getByText('Known-by dates gate evidence', { exact: false }).waitFor();
  await capture(page, 'desktop', 'graph-operational');
  await page.getByLabel('Graph mode').selectOption('structure');
  await page.getByRole('region', { name: 'Temporal graph' }).getByText('Documented structure', { exact: true }).waitFor();
  await page.getByLabel('Dataset').selectOption('angst-zurich-transport');
  await page.getByRole('heading', { name: 'Graph unavailable for this dataset' }).waitFor();
  checked('Heterogeneous graph, entity search, availability snapshots, documented structure and unavailable capability');

  await open(page, 'stance');
  await page.getByLabel('Aggregation policy').selectOption('statement');
  await page.getByLabel('Dataset').selectOption('eder-iraq-commons');
  await page.getByRole('table', { name: 'Observed support with coverage' }).waitFor();
  await page.locator('.trajectory-chart canvas').waitFor();
  await capture(page, 'desktop', 'stance-binary');
  await page.getByLabel('Dataset').selectOption('angst-zurich-transport');
  await page.getByLabel('Window policy').selectOption('rolling_730');
  await page.getByRole('heading', { name: 'Support prevalence and error correction' }).waitFor();
  checked('Native ordinal and binary views, chart table and Zurich window policy');

  await open(page, 'measurement');
  assert.match(await page.locator('.measure-bars').innerText(), /26\.30/);
  await page.getByLabel('Evaluation').selectOption('eder_tfidf_actual');
  await page.getByText('4.32', { exact: false }).first().waitFor();
  await page.getByRole('button', { name: 'Composition & bounds' }).click();
  await page.getByLabel('Assumed unobserved share').selectOption('0.5');
  await page.getByText('−50.0 to +50.0 pp', { exact: true }).waitFor();
  await capture(page, 'desktop', 'measurement-uncertainty');
  await page.getByLabel('Dataset').selectOption('angst-zurich-transport');
  await page.getByRole('heading', { name: 'Insufficient comparable evidence' }).waitFor();
  await capture(page, 'desktop', 'measurement-insufficient');
  checked('Frozen estimator values, decomposition and conditional sensitivity bounds');

  await open(page, 'evidence', '?dataset=eder-iraq-commons&actor=T+Blair&window=2003-03-01');
  await page.getByRole('button', { name: 'T Blair', exact: true }).first().click();
  await page.getByRole('complementary', { name: 'Evidence details' }).getByRole('link', { name: 'Open source record' }).waitFor();
  await capture(page, 'desktop', 'evidence-selected');
  await page.reload();
  await page.getByText('Actor T Blair').waitFor();
  await page.getByRole('button', { name: 'Clear filters' }).click();
  await page.getByRole('button', { name: 'Next page' }).click();
  await page.getByText(/26–50 of/).waitFor();
  checked('Original source locators, URL filter refresh and evidence pagination');

  await open(page, 'laboratory');
  await page.getByLabel('Preset').selectOption('duplicates');
  await page.getByText('72 statements', { exact: true }).waitFor();
  await page.getByText('Insufficient evidence', { exact: true }).waitFor();
  await capture(page, 'desktop', 'laboratory-abstention');
  await page.getByRole('slider', { name: 'Rating noise probability' }).press('ArrowRight');
  await page.getByRole('slider', { name: 'Speaker replacements' }).press('ArrowRight');
  const clock = performance.now();
  const execution = page.waitForResponse(response => response.url().endsWith('/api/v1/laboratory') && response.request().method() === 'POST');
  await page.getByRole('button', { name: 'Run laboratory' }).click();
  const response = await execution;
  audit.performance.combinedLabRoundTripMs = Math.round(performance.now() - clock);
  assert.equal(response.status(), 200);
  const { payload } = await response.json();
  assert.equal(payload.parameters.reobserved_actor_replacements, 1);
  assert.ok(payload.trace.some(row => row.stage === 'speaker_replacement'));
  await page.getByRole('heading', { name: 'Custom perturbation' }).waitFor();
  await page.getByText(/Observation trace ·/).click();
  await page.getByRole('button', { name: 'Next records' }).click();
  await page.getByText(/13–/).waitFor();
  await page.getByLabel('Operation', { exact: true }).selectOption('speaker_replacement');
  await page.getByRole('region', { name: 'Synthetic observation trace' }).getByText('speaker replacement').first().waitFor();
  await capture(page, 'desktop', 'laboratory-combined', true);
  await check(page, 'desktop', 'laboratory-trace', 0);
  const repeated = await page.request.post(base + '/api/v1/laboratory', { data: payload.parameters });
  assert.deepEqual((await repeated.json()).payload, payload);
  await page.getByRole('button', { name: 'Reset laboratory' }).click();
  await page.getByRole('heading', { name: 'Unperturbed fixture' }).waitFor();
  checked('Combined live Python perturbation, trace, abstention and reset');

  await open(page, 'experiments', '?experiment=benchmark_m2');
  await page.getByRole('table', { name: 'Confusion matrix · counts' }).waitFor();
  await page.getByLabel('Research question').selectOption('robustness');
  await page.getByLabel('Experiment').selectOption('controlled_selective');
  await page.getByRole('table', { name: 'Matched-coverage operating points' }).waitFor();
  await page.locator('.trajectory-chart canvas').waitFor();
  await capture(page, 'desktop', 'experiments-risk-coverage');
  await page.getByLabel('Research question').selectOption('feasibility');
  await page.getByRole('heading', { name: 'Party identity and timing feasibility' }).waitFor();
  await capture(page, 'desktop', 'experiments-feasibility');
  checked('Legacy benchmark, native confusion matrix, risk–coverage and survey feasibility');

  const byteReport = await page.evaluate(() => performance.getEntriesByType('resource').filter(r => r.name.includes('/assets/'))
    .map(r => ({ name: new URL(r.name).pathname, transferSize: r.transferSize })));
  audit.performance.experimentAssets = byteReport;
}
try {
  for (const [size, [width, height]] of Object.entries(widths)) {
    await mkdir(path.join(folder, 'screenshots', size), { recursive: true });
    const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1,
      isMobile: size === 'mobile', hasTouch: size === 'mobile', reducedMotion: 'reduce' });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
    for (const route of Object.keys(routes)) {
      const time = await open(page, route);
      await capture(page, size, route, route === 'research' && (size === 'desktop' || size === 'mobile'));
      await check(page, size, route, time);
    }
    if (size === 'desktop') await validateDesktop(page);
    if (size === 'mobile') {
      await open(page, 'graph');
      assert.equal(await page.getByRole('button', { name: 'List', exact: true }).getAttribute('aria-pressed'), 'true');
      await page.getByRole('button', { name: 'Matrix', exact: true }).click();
      await page.getByRole('region', { name: 'Signed actor–claim matrix' }).waitFor();
      await capture(page, 'mobile', 'graph-matrix');
      await check(page, 'mobile', 'matrix', 0);
      await page.getByRole('button', { name: 'Open Studio navigation' }).click();
      await page.getByRole('navigation', { name: 'Studio navigation' }).getByText('Evidence', { exact: true }).click();
      await page.getByRole('heading', { level: 1, name: 'Evidence' }).waitFor();
      checked('Mobile list fallback and Studio navigation');
    }
    assert.deepEqual(errors, [], 'Unexpected console or page errors at ' + size);
    await context.close();
  }
  const failURL = '**/api/v1/registry';
  const page = await browser.newPage();
  await page.route(failURL, route => route.fulfill({ status: 503, json: { detail: 'Injected service failure' } }));
  await page.goto(base + '/studio/overview');
  await page.getByRole('heading', { name: 'Resource unavailable' }).waitFor();
  await page.unroute(failURL);
  await page.getByRole('button', { name: 'Retry' }).click();
  await page.getByRole('heading', { level: 1, name: 'Overview' }).waitFor();
  checked('API failure, explicit state and recovery');
  const labURL = '**/api/v1/laboratory';
  await page.route(labURL, route => route.fulfill({ status: 503, json: { detail: 'Laboratory temporarily unavailable' } }));
  await page.goto(base + '/studio/laboratory');
  await page.getByRole('heading', { name: 'Laboratory execution unavailable' }).waitFor();
  await page.unroute(labURL);
  await page.getByRole('button', { name: 'Retry execution' }).click();
  await page.getByText('33 statements').first().waitFor();
  checked('Failed laboratory request retains settings and can be retried');
  await writeFile(path.join(folder, 'BROWSER_CHECKS.json'), JSON.stringify(audit, null, 2) + '\n');
  const failures = audit.routes.filter(r => r.horizontalOverflow > 0 || r.issues.length);
  if (failures.length) console.error(JSON.stringify(failures, null, 2));
  assert.equal(failures.length, 0, 'Browser audit failed');
  console.log(JSON.stringify({ browser: audit.browser, pages: audit.routes.length, interactions: audit.interactions.length,
    loadedFonts: audit.fonts.length, combinedLabRoundTripMs: audit.performance.combinedLabRoundTripMs }));
} finally {
  await browser.close();
}

