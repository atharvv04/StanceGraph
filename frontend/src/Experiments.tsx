import { lazy, Suspense, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { provenance, useResource, words, type Envelope, type Registry } from './api';
import { pp, signed } from './data';
import { formatValue, Metadata, PageHead, RequestState } from './StudioViews';
import { Empty, Select, Source } from './ui';

const Trend = lazy(() => import('./Trend'));
const groups = ['classification', 'quantification', 'reconstruction', 'robustness', 'feasibility'];
type Row = Record<string, unknown>;
type Score = { dataset: string; model?: string; method?: string; split?: string; native_labels: string[]; n?: number; macro_f1?: number;
  accuracy?: number; confusion?: number[][]; calibration_ece?: number; test_examples_per_second?: number };
type Risk = { total: number; accepted: number; coverage: number; accepted_error_rate: number | null;
  false_alert_rate_all_negatives: number; missed_or_abstained_rate_all_positives: number; precision: number | null };
type Gate = { decision_margin: number; matched_coverage: Record<string, Risk>; curves: Record<string, Risk[]> };
type FactorialRow = { claim: string; window: number; result: { effects: Record<string, number>; residual: number; delta: number } };
type StudySummary = { n?: number; claim_blocks?: number; claim_window_comparisons?: number; errors?: Row; bounds?: Row; signed_edges?: Row };
type Experiment = { scores?: Score[]; datasets?: Record<string, { native_label_order: string[]; models: Record<string, { test: Score }> }>;
  historical_format?: string; scope?: string; native_labels?: string[]; summary?: StudySummary & Row;
  variants?: Record<string, StudySummary>; factorial?: FactorialRow[]; calibration?: Record<string, { counts: number[][] }>;
  scenarios?: Record<string, { trials: number; signed_edge_recovery: Row; transitions: Row; errors: Row }>;
  panels_by_split?: Row; evaluation?: Gate[]; results?: Record<string, Row>; waves?: Record<string, Row>;
  organization_level_evaluation?: string; reason?: string; sources?: unknown;
};

function Table({ caption, headers, rows }: { caption: string; headers: string[]; rows: (string | number | null)[][] }) {
  return <div className="table-scroll" tabIndex={0} role="region" aria-label={caption}><table><caption>{caption}</caption>
    <thead><tr>{headers.map(item => <th scope="col" key={item}>{item}</th>)}</tr></thead>
    <tbody>{rows.map(([name, ...cells], i) => <tr key={i}><th scope="row">{name}</th>{cells.map((c, j) => <td key={j}>{c ?? 'Unavailable'}</td>)}</tr>)}</tbody>
  </table></div>;
}

function Matrix({ names, matrix, caption }: { names: string[]; matrix: number[][]; caption: string }) {
  return <Table caption={caption} headers={['Reference ↓ / prediction →', ...names]} rows={matrix.map((row, i) => [names[i], ...row])} />;
}

function Classifier({ data }: { data: Experiment }) {
  const [index, setIndex] = useState('0');
  const scores = data.scores ?? Object.entries(data.datasets ?? {}).flatMap(([dataset, d]) =>
    Object.entries(d.models).map(([method, model]) => ({ ...model.test, dataset, method, split: 'Historical test', native_labels: d.native_label_order })));
  const selected: Score = scores[Number(index)] ?? scores[0];
  if (!selected) return <Empty title="No compatible benchmark scores"><p>The artifact is available as a typed download.</p></Empty>;
  return <section className="analysis-surface experiment-body"><div className="panel-title"><div><h2>Classification on native labels</h2>
    <p>{data.historical_format ? 'Historical benchmark reader · original field layout' : 'Frozen benchmark results'}</p></div>
    <Select label="Classifier result" value={index} options={scores.map((s, i) => ({ value: String(i), label: s.dataset + ' · ' + (s.method ?? s.model ?? s.split ?? 'result') }))} onChange={setIndex} />
  </div>
    <Table caption="Classifier results" headers={['Dataset / method', 'Split', 'Examples', 'Macro-F1', 'Accuracy', 'ECE', 'Examples/s']}
      rows={scores.map(s => [s.dataset + ' / ' + (s.method ?? s.model ?? 'classifier'), s.split ?? 'Unavailable', s.n ?? null,
        s.macro_f1 == null ? null : s.macro_f1.toFixed(3), s.accuracy == null ? null : s.accuracy.toFixed(3),
        s.calibration_ece?.toFixed(3) ?? null, s.test_examples_per_second?.toFixed(2) ?? null])} />
    {selected.confusion && <Matrix names={selected.native_labels} matrix={selected.confusion} caption="Confusion matrix · counts" />}
    <p className="panel-caption">The benchmarks preserve their native labels. They evaluate classification under their own study conditions.</p>
  </section>;
}

function Selectivity({ rows }: { rows: Gate[] }) {
  const [margin, choose] = useState(String(rows[0].decision_margin));
  const [method, pick] = useState('equal_actor');
  const active = rows.find(r => String(r.decision_margin) === margin) ?? rows[0];
  const points = active.curves[method] ?? [];
  return <section className="analysis-surface experiment-body">
    <div className="panel-title"><div><h2>Risk and coverage</h2><p>Accepted-prediction error on controlled trials</p></div>
      <div className="view-links"><Select label="Decision margin" value={margin} onChange={choose} options={rows.map(r => ({ value: String(r.decision_margin), label: pp(r.decision_margin, 0) + ' pp' }))} />
        <Select label="Ranking method" value={method} onChange={pick} options={Object.keys(active.curves).map(value => ({ value, label: words(value) }))} /></div></div>
    <Suspense fallback={<p role="status">Loading chart…</p>}><Trend numeric points={[]} series={[{
      label: 'Accepted errors (vertical) by prediction coverage (horizontal)', values: points.map(p => p.accepted_error_rate), x: points.map(p => p.coverage),
    }]} /></Suspense>
    <Table caption="Matched-coverage operating points" headers={['Method', 'Accepted / total', 'Coverage', 'Accepted error', 'False alert · all negatives', 'Missed / abstained · all positives']}
      rows={Object.entries(active.matched_coverage).map(([k, v]) => [words(k), v.accepted + ' / ' + v.total,
        pp(v.coverage, 1) + '%', v.accepted_error_rate == null ? null : pp(v.accepted_error_rate, 1) + '%',
        pp(v.false_alert_rate_all_negatives, 1) + '%', pp(v.missed_or_abstained_rate_all_positives, 1) + '%'])} />
    <details className="experiment-detail"><summary>Curve points</summary>
      <Table caption="Risk–coverage curve values" headers={['Coverage', 'Accepted', 'Accepted error']}
        rows={points.map(p => [pp(p.coverage, 1) + '%', p.accepted, p.accepted_error_rate == null ? null : pp(p.accepted_error_rate, 1) + '%'])} />
    </details>
  </section>;
}
function SummaryStudy({ data }: { data: Experiment }) {
  const summaries = Object.entries({ overall: data.summary!, ...(data.variants ?? {}) });
  const [variant, setVariant] = useState('overall');
  const summary = summaries.find(([key]) => key === variant)?.[1] ?? data.summary!;
  const errors = (summary.errors?.fixed_clean_roster ?? summary.errors?.equal_observed_actor ?? {}) as Record<string, { level_mae: number | null; change_mae: number | null; change_n: number }>;
  const bounds = (summary.bounds ?? {}) as Record<string, { contains_reference: number; mean_width: number; n: number }>;
  return <section className="analysis-surface experiment-body">
    <div className="panel-title"><div><h2>Reconstructing observed discourse</h2><p>{data.scope?.startsWith('chronological') ? 'Chronologically held-out evaluation' : 'Exploratory reuse or controlled perturbations'}</p></div>
      {summaries.length > 1 && <Select label="Evaluation frame or scenario" value={variant} onChange={setVariant} options={summaries.map(([value]) => ({ value, label: words(value) }))} />}</div>
    <div className="experiment-meta"><Metadata entries={[['Unique claim blocks', summary.claim_blocks],
      ['Claim-window comparisons', summary.claim_window_comparisons], ['Evaluated records or perturbation draws', summary.n],
      ['Native labels', data.native_labels], ['Scope', data.scope && words(data.scope)]]} /></div>
    {Object.keys(errors).length > 0 && <Table caption="Fixed clean roster · estimation error" headers={['Method', 'Level MAE, pp', 'Change MAE, pp', 'Scored changes']}
      rows={Object.entries(errors).map(([method, scores]) => [words(method), pp(scores.level_mae), pp(scores.change_mae), scores.change_n])} />}
    {Object.keys(bounds).length > 0 && <Table caption="Sensitivity bounds" headers={['Assumption', 'Containment (saved metric)', 'Mean width, pp', 'Cases']}
      rows={Object.entries(bounds).map(([key, value]) => [words(key), formatValue(value.contains_reference), pp(value.mean_width), value.n])} />}
    {summary.signed_edges && <div className="experiment-meta"><h3>Signed edge recovery</h3><Metadata entries={Object.entries(summary.signed_edges).map(([key, value]) => [words(key), value])} /></div>}
    {data.factorial?.length ? <details className="experiment-detail"><summary>Factorial decomposition · {data.factorial.length} panels</summary>
      <Table caption="Order-independent pipeline effects, pp" headers={['Claim / window', 'Term', 'Effect, pp', 'Residual']}
        rows={data.factorial.flatMap(row => Object.entries(row.result.effects).map(([key, value]) => [
          words(row.claim) + ' / ' + row.window, words(key), signed(value, 2), row.result.residual.toExponential(1),
        ]))} /></details> : null}
    <p className="panel-caption">Repeated perturbations reuse observed claim and time blocks. They measure reconstruction of a declared reference, with the listed scope.</p>
  </section>;
}

function Other({ data, id }: { data: Experiment; id: string }) {
  if (data.scenarios) return <section className="analysis-surface experiment-body"><div className="panel-title"><div><h2>Signed graph reconstruction</h2><p>Controlled perturbations of published discourse codes</p></div></div>
    <div className="experiment-meta">{data.panels_by_split && <Metadata entries={Object.entries(data.panels_by_split).map(([k, v]) => [words(k) + ' panels', v])} />}</div>
    <Table caption="Edge agreement by scenario" headers={['Scenario', 'Trials', 'Precision', 'Recall']}
      rows={Object.entries(data.scenarios).map(([key, v]) => [words(key), v.trials, formatValue(v.signed_edge_recovery.precision), formatValue(v.signed_edge_recovery.recall)])} />
  </section>;
  if (data.calibration) return <section className="analysis-surface experiment-body"><div className="panel-title"><div><h2>Estimated error channels</h2><p>Development calibration · reference by predicted native class</p></div></div>
    {Object.entries(data.calibration).filter(([, r]) => Array.isArray(r.counts)).map(([key, r], i) =>
      <details className="experiment-detail" key={key} open={i === 0}><summary>{words(key)}</summary>
        <Matrix names={r.counts.length === 3 ? ['opposition', 'irrelevant', 'support'] : ['opposition', 'support']} matrix={r.counts} caption={'Calibration matrix · ' + key} /></details>)}
  </section>;
  if (data.waves) return <section className="analysis-surface experiment-body"><div className="panel-title"><div><h2>Party identity and timing feasibility</h2>
    <p>Netherlands · independent expert survey reference</p></div></div>
    <div className="experiment-meta"><p>{data.reason}</p>{Object.entries(data.waves).map(([year, row]) =>
      <details className="experiment-detail" key={year}><summary>CHES wave {year}</summary>
        <Metadata entries={Object.entries(row).filter(([, v]) => typeof v !== 'object').map(([key, value]) => [words(key), value])} /></details>)}</div>
    <p className="panel-caption">The join audits identity and temporal overlap. Independent organization-level stance-transition validation remains unavailable.</p>
  </section>;
  if (id === 'angst_temporal' && data.summary) return <section className="analysis-surface experiment-body"><div className="panel-title"><div><h2>Temporal resolution</h2>
    <p>Trailing evidence and different estimation windows</p></div></div>
    <Table caption="Window-width trade-off" headers={['Policy', 'Mean days', 'Points', 'Material annual changes', 'Attenuated below margin']}
      rows={Object.entries(data.summary as Record<string, Row>).map(([key, row]) => [words(key), formatValue(row.mean_days), formatValue(row.points),
        formatValue(row.material_calendar_changes), formatValue(row.attenuated_below_margin)])} />
  </section>;
  const raw = data as unknown as Record<string, Row>;
  return <section className="analysis-surface experiment-body"><div className="panel-title"><div><h2>Published analytical summary</h2><p>Frozen artifact · structured data download</p></div></div>
    {Object.entries(data.results ?? raw.audit ?? {}).filter(([, v]) => typeof v !== 'object' || v !== null).slice(0, 18).map(([key, value]) =>
      <div className="experiment-meta" key={key}><h3>{words(key)}</h3>
        {typeof value === 'object' && value ? <Metadata entries={Object.entries(value).filter(([, v]) => typeof v !== 'object').map(([k, v]) => [words(k), v])} />
          : <p>{formatValue(value)}</p>}</div>)}
  </section>;
}

export default function Experiments({ registry }: { registry: Registry }) {
  const [params, set] = useSearchParams();
  const current = registry.experiments.find(x => x.id === params.get('experiment')) ?? registry.experiments.find(x => x.id === 'angst_actual')!;
  const url = '/api/v1/experiments/' + current.id;
  const blob = useResource<Envelope<Experiment>>(url);
  const data = blob.value?.payload;
  function choose(experiment: string) {
    const next = new URLSearchParams(params);
    next.set('experiment', experiment);
    set(next);
  }
  return <div className="analysis-page experiments-page">
    <PageHead title="Experiments" action={<a className="button secondary" href={url} download={current.id + '.json'}>Download result JSON</a>}>Read the frozen evaluations with their reference frames, provenance and limits.</PageHead>
    <div className="analysis-toolbar">
      <Select label="Research question" value={current.group} onChange={value => choose(registry.experiments.find(e => e.group === value)!.id)}
        options={groups.map(group => ({ value: group, label: words(group) }))} />
      <Select label="Experiment" value={current.id} onChange={choose}
        options={registry.experiments.filter(e => e.group === current.group).map(e => ({ value: e.id, label: e.title }))} />
    </div>
    <div className="scope-line">{provenance(current.kind)} · Artifact schema {current.schema_version}</div>
    {blob.error || blob.pending ? <RequestState state={blob} title="Loading experiment" /> : !data ? <Empty title="Experiment unavailable"><p>{blob.value?.reason}</p></Empty>
      : current.group === 'classification' ? <Classifier key={current.id} data={data} />
      : data.evaluation ? <Selectivity rows={data.evaluation} />
      : data.summary?.errors ? <SummaryStudy key={current.id} data={data} />
      : <Other data={data} id={current.id} />}
    <div className="after-panel"><Source href="https://github.com/atharvv04/StanceGraph">Reproduction source</Source></div>
  </div>;
}

