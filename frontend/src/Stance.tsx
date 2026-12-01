import { lazy, Suspense } from 'react';
import { Link } from 'react-router-dom';
import { claims, datasetApi, provenance, studioPath, useResource, words, type Envelope, type Registry } from './api';
import { pp, type Trajectory } from './data';
import { CoverageAlternative, DatasetSelect, PageHead, RequestState, useDataset } from './StudioViews';
import { Empty, Select } from './ui';

const Trend = lazy(() => import('./Trend'));
const policyOptions = [
  { value: 'statement', label: 'Statement weighted' }, { value: 'equal_actor', label: 'Equal actor' },
  { value: 'role_aware', label: 'Role aware' }, { value: 'official_only', label: 'Official source only' },
];
const ordinalKeys = ['-2', '-1', '0', '1', '2'];
type Aggregate = { evidence: number; actors: number; distribution: Record<string, number> | null; disagreement_tv: number | null };
type OrdinalRow = { issue_id: string; month: string; level: string; entity: string; policies: Record<string, Aggregate> };
type BinaryRow = { claim_id: string; window_id: string; n: number; actors: number; support_share: number | null;
  native_label_counts: Record<string, number> };
type TemporalRow = Trajectory & { claim: string; policy: string; duration_days: number; scored_actors: number };
type StancePayload = OrdinalRow[] | BinaryRow[] | { points: TemporalRow[] };

export default function Stance({ registry }: { registry: Registry }) {
  const { dataset, params, set, change } = useDataset(registry);
  const ordinal = dataset.native_scale === 'ordinal_5';
  const zurich = dataset.id === 'angst-zurich-transport';
  const defaultClaim = dataset.id === 'cjp' ? 'exam' : dataset.id === 'eder-iraq-commons' ? '22 - war'
    : zurich ? 'more_biking' : Object.keys(dataset.claims)[0];
  const claim = params.get('claim') && dataset.claims[params.get('claim')!] ? params.get('claim')! : defaultClaim;
  const policy = params.get('policy') ?? 'equal_actor';
  const level = params.get('level') ?? 'organization';
  const entity = params.get('entity') ?? '';
  const windowPolicy = params.get('windowPolicy') ?? 'fixed_calendar';
  const selectedWindow = params.get('window') ?? '';
  const supported = dataset.resources.includes('trajectories');
  const result = useResource<Envelope<StancePayload>>(supported ? datasetApi(dataset.id, 'resources/trajectories', { claim, level: ordinal ? level : '' }) : null);
  const payload = result.value?.payload;
  const rows = ordinal && Array.isArray(payload) ? payload as OrdinalRow[] : [];
  const entities = [...new Set(rows.map(r => r.entity))];
  const activeEntity = entities.includes(entity) ? entity : entities[0];
  const ordinalRows = rows.filter(r => r.entity === activeEntity).sort((a, b) => a.month.localeCompare(b.month));
  const binary = !ordinal && Array.isArray(payload) ? payload as BinaryRow[] : [];
  const temporal = payload && !Array.isArray(payload) ? payload.points.filter(p => p.policy === windowPolicy).sort((a, b) => a.endpoint.localeCompare(b.endpoint)) : [];
  return <div className="analysis-page stance-page">
    <PageHead title="Stance Analysis">Compare coded distributions and evidence coverage within the native label scale.</PageHead>
    <div className="analysis-toolbar">
      <DatasetSelect registry={registry} dataset={dataset} change={change} />
      {supported && <Select label="Claim" value={claim} options={claims(dataset, false)} onChange={v => set({ claim: v, entity: '' })} />}
      {supported && (ordinal ? <>
        <Select label="Aggregation policy" value={policy} options={policyOptions} onChange={v => set({ policy: v })} />
        <Select label="Unit" value={level} options={['organization', 'person', 'role'].map(value => ({ value, label: value }))} onChange={v => set({ level: v, entity: '' })} />
        {entities.length > 1 && <Select label="Entity" value={activeEntity} options={entities.map(value => ({ value, label: value }))} onChange={v => set({ entity: v })} />}
      </> : zurich && <Select label="Window policy" value={windowPolicy} options={['fixed_calendar', 'rolling_730', 'evidence_count_15', 'adaptive_730']
        .map(value => ({ value, label: words(value) }))} onChange={v => set({ windowPolicy: v })} />)}
    </div>
    <p className="scope-line">{provenance(dataset.label_origin)} · {dataset.definitions?.[claim] ?? dataset.claims[claim]}</p>
    {!supported ? <Empty title="Trajectories unavailable for this dataset"><CoverageAlternative dataset={dataset} reason="Trajectory data is unavailable in this release." /></Empty>
      : result.pending || result.error ? <RequestState state={result} title="Loading trajectories" /> :
      ordinal && ordinalRows.length ? <section className="analysis-surface">
        <div className="panel-title"><div><h2>Ordinal distribution</h2><p>Share within each observed month · {policyOptions.find(x => x.value === policy)?.label}</p></div></div>
        <div className="ordinal-legend">{ordinalKeys.map((key, i) => <span key={key}><i className={'ordinal-' + i} />{key}</span>)}</div>
        <div className="ordinal-panel" aria-hidden="true">{ordinalRows.map(row => <div className="ordinal-row" key={row.month}>
          <span className="num">{row.month}</span>
          <div className="ordinal-track">{row.policies[policy]?.distribution ? ordinalKeys.map((key, i) =>
            <i key={key} className={'ordinal-' + i} style={{ width: pp(row.policies[policy].distribution?.[key] ?? 0) + '%' }} />) : <span>No usable ratings</span>}</div>
          <small>{row.policies[policy]?.evidence ?? 0} coded</small>
        </div>)}</div>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Ordinal stance distribution">
          <table><caption>Native rating share, evidence and disagreement</caption><thead><tr>
            <th scope="col">Month</th>{ordinalKeys.map(key => <th scope="col" key={key}>{key}</th>)}
            <th scope="col">Evidence</th><th scope="col">Actors</th><th scope="col">Disagreement TV</th></tr></thead>
            <tbody>{ordinalRows.map(row => {
              const v = row.policies[policy];
              return <tr key={row.month} aria-current={row.month === selectedWindow ? 'date' : undefined}><th scope="row">{row.month}</th>{ordinalKeys.map(key => <td className="num" key={key}>{v?.distribution ? pp(v.distribution[key], 1) + '%' : '—'}</td>)}
                <td className="num">{v?.evidence ?? 0}</td><td className="num">{v?.actors ?? 0}</td>
                <td className="num">{v?.disagreement_tv == null ? 'Unavailable' : v.disagreement_tv.toFixed(3)}</td></tr>;
            })}</tbody></table>
        </div>
        <p className="panel-caption">Disagreement is the saved total-variation measure. Missing and epsilon observations are excluded from the displayed ordinal distribution.</p>
      </section> : binary.length ? <section className="analysis-surface">
        <div className="panel-title"><div><h2>Support across observed windows</h2><p>Published binary codes · statement prevalence</p></div></div>
        <Suspense fallback={<p role="status">Loading chart…</p>}><Trend points={binary.map(r => r.window_id.slice(0, 7))}
          series={[{ label: 'Observed support share', values: binary.map(r => r.support_share) }]} /></Suspense>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Binary stance trajectory">
          <table><caption>Observed support with coverage</caption><thead><tr><th scope="col">Window start</th><th scope="col">Codes</th><th scope="col">Actors</th>
            {Object.values(dataset.labels).map(label => <th scope="col" key={label}>{label} codes</th>)}<th scope="col">Support share</th></tr></thead>
            <tbody>{binary.map(row => <tr key={row.window_id} aria-current={row.window_id === selectedWindow ? 'date' : undefined}><th scope="row">{row.window_id}</th><td className="num">{row.n}</td><td className="num">{row.actors}</td>
              {Object.keys(dataset.labels).map(key => <td className="num" key={key}>{row.native_label_counts[key] ?? 0}</td>)}
              <td className="num">{row.support_share == null ? 'Unavailable' : pp(row.support_share, 1) + '%'}</td></tr>)}</tbody></table>
        </div>
      </section> : temporal.length ? <section className="analysis-surface">
        <div className="panel-title"><div><h2>Support prevalence and error correction</h2><p>Zurich · {words(windowPolicy)} · support, opposition and irrelevant codes</p></div></div>
        <Suspense fallback={<p role="status">Loading chart…</p>}><Trend points={temporal.map(row => row.endpoint)}
          series={[{ label: 'Human-coded reference', values: temporal.map(row => row.own_reference) },
            { label: 'Equal actor', values: temporal.map(row => row.cc) }, { label: 'Joint adjustment', values: temporal.map(row => row.joint) }]} /></Suspense>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Zurich trajectory values">
          <table><caption>Predictions and human-coded reference by window</caption><thead><tr><th scope="col">Window end</th><th scope="col">Days</th><th scope="col">Codes</th>
            <th scope="col">Human-coded %</th><th scope="col">Equal actor %</th><th scope="col">Joint %</th></tr></thead>
            <tbody>{temporal.map(row => <tr key={row.endpoint}><th scope="row">{row.endpoint}</th><td className="num">{row.duration_days}</td><td className="num">{row.scored_n}</td>
              <td className="num">{pp(row.own_reference, 1)}</td><td className="num">{pp(row.cc, 1)}</td><td className="num">{pp(row.joint, 1)}</td></tr>)}</tbody></table>
        </div>
        <p className="panel-caption">Window policies use different evidence spans. Wider windows can attenuate observed changes.</p>
      </section> : <Empty title="No eligible trajectory"><p>Choose a different claim, actor scope or window policy.</p></Empty>}
    <div className="view-links after-panel">
      {dataset.resources.includes('evidence') && <Link className="read-link" to={studioPath('evidence', { dataset: dataset.id, claim, window: selectedWindow })}>Inspect the underlying evidence</Link>}
      {dataset.resources.includes('sensitivity') && <Link className="read-link" to={studioPath('measurement', { dataset: dataset.id, pane: 'composition', claim })}>Inspect composition and bounds</Link>}
    </div>
  </div>;
}

