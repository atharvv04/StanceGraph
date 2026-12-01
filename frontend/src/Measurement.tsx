import { Link } from 'react-router-dom';
import { claims, datasetApi, studioPath, useResource, words, type Envelope, type Registry } from './api';
import { methods, pp, signed, type Components, type Metrics } from './data';
import { assessLabel, Decomposition } from './LabResults';
import { CoverageAlternative, DatasetSelect, Metadata, PageHead, RequestState, useDataset } from './StudioViews';
import { Empty, Segments, Select, Source } from './ui';

export type EvaluationSummary = {
  n: number; claim_blocks: number; claim_window_comparisons: number; errors: Record<string, Record<string, Metrics>>;
  bounds?: Record<string, { contains_reference: number; mean_width: number; n: number }>;
};
export type MeasurementStudy = {
  scope: string; native_labels: string[]; summary: EvaluationSummary; variants: Record<string, EvaluationSummary>;
};
type Comparison = { claim: string; months: string[]; observations: number[]; strict_status: string; comparable_actors: number;
  equal_actor_decomposition: Components | null; conditional_change_bounds: Record<string, [number, number]> };
type CaseSensitivity = { adjacent_comparisons: Comparison[]; audit: Record<string, number>; missingness_status: string;
  calibration_status: string; strict_status_counts: Record<string, number> };
type StrictRow = { issue_id: string; months: string[]; assessment: { settings: { margin: number }; interval?: [number, number] | null } };

const evaluations = [
  { value: 'angst_actual', label: 'Zurich · paired evidence' }, { value: 'angst_full', label: 'Zurich · full reference' },
  { value: 'eder_tfidf_actual', label: 'UK Commons · TF-IDF' }, { value: 'eder_deberta_actual', label: 'UK Commons · DeBERTa' },
];
const displayMethods = ['statement_cc', 'equal_actor_cc', 'statement_acc', 'joint_acc'];

export function Interval({ bound, estimate, margin }: { bound: [number, number]; estimate: number; margin?: number }) {
  const x = (v: number) => (1 + v) * 50 + '%';
  return <div className="interval-figure">
    <div className="interval-track" aria-hidden="true">
      {margin !== undefined && <span className="interval-margin" style={{ left: x(-margin), width: margin * 100 + '%' }} />}
      <span className="interval-bound" style={{ left: x(bound[0]), width: (bound[1] - bound[0]) * 50 + '%' }} />
      <i className="interval-estimate" style={{ left: x(estimate) }} />
    </div>
    <div className="measure-axis" aria-hidden="true"><span>−100</span><span>0</span><span>+100 pp</span></div>
    <Metadata entries={[['Conditional interval', `${signed(bound[0])} to ${signed(bound[1])} pp`],
      ['Observed change', signed(estimate) + ' pp'], ...(margin === undefined ? [] : [['Strict margin', '±' + pp(margin, 0) + ' pp'] as [string, unknown]])]} />
  </div>;
}

export default function Measurement({ registry }: { registry: Registry }) {
  const { dataset, params, set, change } = useDataset(registry);
  const pane = params.get('pane') === 'composition' ? 'composition' : 'methods';
  const metric = params.get('metric') === 'level_mae' ? 'level_mae' : 'change_mae';
  const assumption = ['0', '0.25', '0.5'].includes(params.get('missing') ?? '') ? params.get('missing')! : '0.25';
  const targets = ['fixed_clean_roster', 'statement', 'equal_observed_actor', 'continuing'];
  const target = targets.find(value => value === params.get('estimand')) ?? targets[0];
  const evaluation = params.get('evaluation') ?? (dataset.id === 'eder-iraq-commons' ? 'eder_tfidf_actual' : 'angst_actual');
  const identifier = evaluations.find(v => v.value === evaluation)?.value ?? 'angst_actual';
  const result = useResource<Envelope<MeasurementStudy>>(pane === 'methods' ?
    '/api/v1/experiments/' + (identifier === 'angst_full' ? 'angst_actual' : identifier) : null);
  const sensitivity = useResource<Envelope<CaseSensitivity>>(pane === 'composition' ? datasetApi(dataset.id, 'resources/sensitivity') : null);
  const strict = useResource<Envelope<StrictRow[]>>(pane === 'composition' && dataset.resources.includes('comparisons') ?
    datasetApi(dataset.id, 'resources/comparisons') : null);
  const study = result.value?.payload;
  const summary = identifier === 'angst_full' ? study?.variants.full_human_frame : study?.summary;
  const setMetrics = summary?.errors[target];
  const comparisonList = sensitivity.value?.payload?.adjacent_comparisons ?? [];
  const filtered = comparisonList.filter(c => !params.get('claim') || c.claim === params.get('claim'));
  const comparison = filtered.find(c => c.claim + '/' + c.months.join('/') === params.get('comparison'))
    ?? filtered.find(c => c.claim === 'vote' && c.months.join('/') === '2026-09/2026-10')
    ?? filtered.find(c => c.equal_actor_decomposition && c.comparable_actors > 0) ?? filtered[0];
  const comp = comparison?.equal_actor_decomposition;
  const bound = comparison?.conditional_change_bounds?.[assumption];
  const margin = strict.value?.payload?.find(row => row.issue_id === comparison?.claim && row.months.join() === comparison?.months.join())?.assessment.settings.margin;
  const histogram = displayMethods.filter(key => setMetrics?.[key]?.[metric] != null);
  const max = Math.max(.4, ...histogram.map(k => setMetrics?.[k]?.[metric] ?? 0));
  const labelMap = (id: string) => methods[id] ?? words(id);
  return <div className="analysis-page measurement-page">
    <PageHead title="Measurement Analysis" action={<Source href="https://github.com/atharvv04/StanceGraph/blob/main/scripts/final_quantification.py">Evaluation source code</Source>}>Inspect the reference estimand, coverage and assumptions behind each result.</PageHead>
    <div className="analysis-toolbar measurement-toolbar">
      {pane === 'methods' ? <>
        <Select label="Evaluation" value={identifier} options={evaluations} onChange={value => set({ evaluation: value })} />
        <Select label="Reference estimand" value={target} onChange={estimand => set({ estimand })} options={targets
          .map(value => ({ value, label: words(value) }))} />
      </> : <>
        <DatasetSelect registry={registry} dataset={dataset} change={id => set({ dataset: id, pane: 'composition' }, true)} />
        {comparisonList.length > 0 && <Select label="Claim" value={params.get('claim') ?? ''} options={claims(dataset)} onChange={claim => set({ claim, comparison: '' })} />}
        {comparison && <Select label="Adjacent comparison" value={comparison.claim + '/' + comparison.months.join('/')} options={filtered.map(x => ({
          value: x.claim + '/' + x.months.join('/'), label: `${dataset.claims[x.claim]} · ${x.months.join(' to ')}`,
        }))} onChange={value => set({ comparison: value })} />}
      </>}
      <Segments label="Analysis view" value={pane} onChange={value => set({ pane: value })} options={[
        { value: 'methods', label: 'Method comparison' }, { value: 'composition', label: 'Composition & bounds' },
      ]} />
    </div>
    {pane === 'methods' && (result.pending || result.error ? <RequestState state={result} title="Loading evaluation" />
      : !summary || !setMetrics ? <Empty title="No eligible evaluation"><p>Choose a different reference estimand.</p></Empty> : <>
        <div className="measure-grid">
          <section className="analysis-surface"><div className="panel-title"><div><h2>Reconstruction error</h2><p>Mean absolute error · percentage points</p></div>
            <Segments label="Error metric" value={metric} onChange={metric => set({ metric })} options={[{ value: 'change_mae', label: 'Change' }, { value: 'level_mae', label: 'Level' }]} /></div>
            {histogram.length > 0 ? <div className="measure-bars">{histogram.map((key, i) => <div className={'measure-bar mbar-' + i} key={key}>
              <div><span>{labelMap(key)}</span><strong>{pp(setMetrics[key][metric])} <small>pp</small></strong></div>
              <div className="measure-track" aria-hidden="true"><i style={{ width: ((setMetrics[key][metric] ?? 0) / max * 100) + '%' }} /></div>
            </div>)}<div className="measure-axis" aria-hidden="true">{[0, .25, .5, .75, 1].map(v => <span key={v}>{Number(pp(v * max, 1))}</span>)}</div></div>
            : <p className="panel-caption">Available methods for this estimand are listed in the table.</p>}
          </section>
          <aside className="measure-context"><h2>Reference and coverage</h2>
            {setMetrics.joint_acc?.[metric] != null && setMetrics.equal_actor_cc?.[metric] != null &&
              <p className="context-result"><strong className="num">{signed(setMetrics.joint_acc[metric] - setMetrics.equal_actor_cc[metric], 2)} pp</strong>
                <span>Joint adjustment versus equal-actor counting</span></p>}
            <Metadata entries={[
              ['Claim-window comparisons', summary.claim_window_comparisons], ['Distinct claim blocks', summary.claim_blocks],
              ['Evaluation scope', study?.scope.startsWith('chronological') ? 'Later years held out' : 'Exploratory corpus reuse'],
              ['Native labels', study?.native_labels], ['Reference estimand', words(target)],
            ]} />
            <Link className="read-link" to={studioPath('experiments', { dataset: dataset.id, experiment: identifier === 'angst_full' ? 'angst_actual' : identifier })}>Open full evaluation</Link>
          </aside>
        </div>
        <div className="table-scroll analysis-table" role="region" aria-label="Estimator error table" tabIndex={0}><table>
          <caption>Measured errors by estimator</caption><thead><tr><th scope="col">Estimator</th><th scope="col">Level MAE, pp</th><th scope="col">Change MAE, pp</th><th scope="col">Scored changes</th></tr></thead>
          <tbody>{Object.entries(setMetrics).map(([key, r]) => <tr key={key}><th scope="row">{labelMap(key)}</th>
            <td className="num">{pp(r.level_mae)}</td><td className="num">{pp(r.change_mae)}</td><td className="num">{r.change_n}</td></tr>)}</tbody></table>
        </div></>)}
    {pane === 'composition' && (sensitivity.pending || sensitivity.error ? <RequestState state={sensitivity} title="Loading composition evidence" />
      : !comparison || !comp || !bound ? <Empty title="Insufficient comparable evidence">
        {comparison && <p>{comparison.observations.join(' and ')} observations in the selected windows. {comparison.comparable_actors} continuing actors.</p>}
        <CoverageAlternative dataset={dataset} reason={sensitivity.value?.reason ?? 'This selection has no comparable decomposition under the selected assumption.'} />
        <p><Link className="read-link" to={studioPath('measurement', { dataset: 'angst-zurich-transport', evaluation: 'angst_actual' })}>Compare the evaluated Zurich methods</Link></p></Empty>
        : <div className="measure-grid">
          <section className="analysis-surface"><div className="panel-title"><div><h2>{dataset.claims[comparison.claim] ?? comparison.claim}</h2>
            <p>{comparison.months.join(' to ')} · {comparison.observations.join(' and ')} observations · {comparison.comparable_actors} continuing actors</p></div></div>
            <Decomposition value={comp} />
            <p className="panel-caption">Equal-actor directional contrast counts ratings at least +1. The decomposition describes the observed speakers.</p>
          </section>
          <aside className="measure-context"><h2>Missing-evidence sensitivity</h2>
            <Select label="Assumed unobserved share" value={assumption} onChange={missing => set({ missing })} options={Object.keys(comparison.conditional_change_bounds)
              .map(value => ({ value, label: pp(Number(value), 0) + '% per period' }))} />
            <Interval bound={bound} estimate={comp.observed_change} margin={margin} />
            <p>These conditional bounds use an assumed missing share. They express sensitivity to the missing evidence.</p>
            <p className="evidence-status">Strict transition assessment · {assessLabel(comparison.strict_status)}</p>
            {comp.matched_equal_change != null && <p>Matched-cohort change {signed(comp.matched_equal_change)} pp.</p>}
            <Link className="read-link" to={studioPath('evidence', { dataset: dataset.id, claim: comparison.claim })}>Inspect evidence for this claim</Link>
          </aside>
        </div>)}
  </div>;
}

