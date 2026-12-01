import { ArrowRight, Search } from 'lucide-react';
import { useState, type ReactNode } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { claims, datasetApi, provenance, scale, studioPath, useResource, words,
  type Dataset, type Envelope, type EvidenceRow, type Page, type Registry } from './api';
import { Empty, Select, Source } from './ui';

export function PageHead({ title, children, action }: { title: string; children: ReactNode; action?: ReactNode }) {
  return <div className="page-head"><div><h1>{title}</h1><p>{children}</p></div>{action}</div>;
}
export function RequestState({ state, title = 'Loading evidence' }: { state: { pending: boolean; error?: string; retry: () => void }; title?: string }) {
  return state.error ? <Empty title="Resource unavailable"><p>{state.error}</p>
    <button className="button secondary" type="button" onClick={state.retry}>Retry</button></Empty>
    : <div role="status" className="resource-loading">{state.pending ? `${title}…` : 'No resource selected.'}</div>;
}
export function useDataset(registry: Registry, fallback = 'cjp') {
  const [params, update] = useSearchParams();
  const dataset = registry.datasets.find(d => d.id === params.get('dataset')) ?? registry.datasets.find(d => d.id === fallback) ?? registry.datasets[0];
  function set(changes: Record<string, string | undefined>, replace = false) {
    const later = new URLSearchParams(replace ? {} : params);
    if (!later.has('dataset')) later.set('dataset', dataset.id);
    for (const [key, value] of Object.entries(changes)) {
      if (value) later.set(key, value);
      else later.delete(key);
    }
    update(later);
  }
  return { dataset, params, set, change: (id: string) => set({ dataset: id }, true) };
}
export function DatasetSelect({ registry, dataset, change }: { registry: Registry; dataset: Dataset; change: (value: string) => void }) {
  return <Select label="Dataset" value={dataset.id} onChange={change} options={registry.datasets.map(d => ({ value: d.id, label: d.name }))} />;
}
export function TextSearch({ label, initial, onSearch }: { label: string; initial: string; onSearch: (value: string) => void }) {
  const [edit, set] = useState(initial);
  return <form className="search-form" onSubmit={event => { event.preventDefault(); onSearch(edit.trim()); }}>
    <label className="field"><span>{label}</span><input type="search" maxLength={120} value={edit} onChange={event => set(event.target.value)} /></label>
    <button type="submit" className="icon-button" aria-label="Search"><Search size={16} /></button>
  </form>;
}
export function formatValue(value: unknown) {
  if (value === null || value === undefined || value === '') return 'Unavailable';
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  if (Array.isArray(value)) return value.every(item => typeof item !== 'object') ? value.join(', ') : 'See details';
  if (typeof value === 'number') return value.toLocaleString('en-US', { maximumFractionDigits: 4 });
  return typeof value === 'string' ? value : 'See details';
}
export function Metadata({ entries }: { entries: [string, unknown][] }) {
  return <dl className="plain-meta">{entries.map(([label, value]) =>
    <div key={label}><dt>{label}</dt><dd>{formatValue(value)}</dd></div>)}</dl>;
}

export function CoverageAlternative({ dataset, reason }: { dataset: Dataset; reason: string }) {
  const coverage = useResource<Envelope<Record<string, unknown>>>(datasetApi(dataset.id, 'resources/coverage'));
  const record = coverage.value?.payload;
  const entities = record?.entities as Record<string, number> | undefined;
  const tagged = record?.human as Record<string, number> | undefined;
  const count = record?.observations ?? entities?.observations ?? tagged?.rows;
  return <><p>{dataset.unavailable_reason ?? reason}</p>
    {typeof count === 'number' && <p>{count.toLocaleString()} observations in the source coverage report.</p>}
    <Link className="read-link" to={studioPath('overview', { dataset: dataset.id })}>Open dataset coverage</Link></>;
}

export function Overview({ registry }: { registry: Registry }) {
  const { dataset, change } = useDataset(registry);
  const coverage = useResource<Envelope<Record<string, unknown>>>(datasetApi(dataset.id, 'resources/coverage'));
  const model = coverage.value?.payload;
  const counts = model?.entities as Record<string, number> | undefined;
  const human = model?.human as Record<string, number> | undefined;
  const summary = counts ? {
    Statements: counts.statements, Documents: counts.documents, Observations: counts.observations,
    'Attributed speakers': model?.speakers, 'Archive cutoff': model?.cutoff,
  } : human ? { 'Published codes': human.rows, Actors: human.actors, Claims: human.claims,
    'Paired keys': model?.unambiguous_paired_keys } : model ? {
    'Published codes': model.observations, Actors: model.actors, Claims: model.claims, Documents: model.documents,
  } : {};
  return <div className="analysis-page">
    <PageHead title="Overview">Explore the discourse corpora and the analyses each one supports.</PageHead>
    <div className="analysis-toolbar"><DatasetSelect registry={registry} dataset={dataset} change={change} /></div>
    <div className="overview-grid">
      <section className="analysis-surface"><div className="panel-title"><div><h2>Discourse corpora</h2><p>Five datasets · distinct native scales</p></div></div>
        <div className="table-scroll" role="region" aria-label="Discourse corpora table" tabIndex={0}>
          <table><thead><tr><th scope="col">Dataset</th><th scope="col">Scale</th><th scope="col">Label provenance</th></tr></thead>
            <tbody>{registry.datasets.map(item => <tr key={item.id}><th scope="row"><button className="table-action" aria-pressed={item.id === dataset.id}
              onClick={() => change(item.id)}>{item.title}</button></th><td>{scale(item)}</td><td>{provenance(item.label_origin)}</td></tr>)}</tbody>
          </table>
        </div>
      </section>
      <aside className="measure-context"><h2>{dataset.title}</h2>
        {coverage.pending || coverage.error ? <RequestState state={coverage} title="Loading coverage" /> : <Metadata entries={Object.entries(summary)} />}
        <p>{dataset.license}</p>
        {dataset.source && <Source href={dataset.source}>Reference release</Source>}
        <div className="view-links">
          {dataset.graphs.length > 0 && <Link className="read-link" to={studioPath('graph', { dataset: dataset.id })}>Graph Explorer <ArrowRight size={14} /></Link>}
          {dataset.resources.includes('trajectories') && <Link className="read-link" to={studioPath('stance', { dataset: dataset.id })}>Stance Analysis <ArrowRight size={14} /></Link>}
          {dataset.resources.includes('evidence') && <Link className="read-link" to={studioPath('evidence', { dataset: dataset.id })}>Source evidence <ArrowRight size={14} /></Link>}
        </div>
      </aside>
    </div>
    <section className="flat-section"><h2>Independent survey feasibility</h2>
      <p>ParlaMint–CHES documents party identity joins and timing scope for the Netherlands. The resource sits outside the five discourse corpora.</p>
      <Link className="read-link" to={studioPath('experiments', { experiment: 'parlamint_ches' })}>Inspect the feasibility audit <ArrowRight size={14} /></Link>
    </section>
  </div>;
}

export function EvidenceDetail({ row, dataset }: { row: EvidenceRow; dataset: Dataset }) {
  return <div className="evidence-detail">
    <Metadata entries={[
      ['Actor identifier', row.actor_id], ['Organization', row.organization], ['Claim', row.claim_id && dataset.definitions?.[row.claim_id]],
      ['Native label', row.native_label == null ? null : dataset.labels[row.native_label] ?? row.native_label],
      ...(row.epsilon_reason ? [['Epsilon reason', words(row.epsilon_reason)] as [string, unknown]] : []),
      ...(row.zero_subtype ? [['Zero subtype', words(row.zero_subtype)] as [string, unknown]] : []),
      ['Annotation provenance', row.label_origin && provenance(row.label_origin)],
      ['Original document', row.document_id], ['Source locator', row.locator],
      ['Date basis', row.date_semantics && words(row.date_semantics)], ['Occurrence', row.day],
      ['Published', row.published_on], ['Evidence available', row.available_on],
      ['Rating available', row.label_available_on], ['Retrieved', row.retrieved_at],
      ['Attribution', row.uncertain_speaker ? 'Uncertain speaker' : row.attribution && words(row.attribution)],
      ...(row.upstream_day && row.upstream_day !== row.day ? [['Upstream date', row.upstream_day] as [string, unknown]] : []),
    ]} />
    <div className="view-links">
      {row.source_url && <Source href={row.source_url}>Open source record</Source>}
      {row.date_correction_source && <Source href={row.date_correction_source}>Date correction evidence</Source>}
    </div>
  </div>;
}

export function Evidence({ registry }: { registry: Registry }) {
  const { dataset, params, set, change } = useDataset(registry);
  const term = params.get('q') ?? '';
  const claim = params.get('claim') ?? '';
  const label = params.get('label') ?? '';
  const actor = params.get('actor') ?? '';
  const statement = params.get('statement') ?? '';
  const source = params.get('source') ?? '';
  const window = params.get('window') ?? '';
  const offset = Math.max(0, Number(params.get('offset')) || 0);
  const [selected, select] = useState<string | number | null>(null);
  const data = useResource<Envelope<Page<EvidenceRow>>>(datasetApi(dataset.id, 'evidence', { q: term, claim, label, actor, statement, source, window, offset }));
  const table = data.value?.payload;
  const row = table?.rows.find(item => item.id === selected);
  return <div className="analysis-page evidence-page">
    <PageHead title="Evidence">Trace a label to a source locator, date basis and attribution.</PageHead>
    <div className="analysis-toolbar">
      <DatasetSelect registry={registry} dataset={dataset} change={id => { select(null); change(id); }} />
      <TextSearch key={dataset.id + term} label="Search actor, claim or source" initial={term}
        onSearch={q => { select(null); set({ q, offset: '' }); }} />
      <Select label="Claim" value={claim} options={claims(dataset)} onChange={v => set({ claim: v, offset: '' })} />
      <Select label="Native label" value={label} options={[{ value: '', label: 'All labels' }, ...Object.entries(dataset.labels).map(([value, name]) => ({ value, label: name }))]}
        onChange={v => set({ label: v, offset: '' })} />
    </div>
    {(actor || statement || source || window || term || label || claim) && <div className="filter-context">
      {actor && <span>Actor {actor}</span>}{statement && <span>Statement {statement}</span>}
      {source && <span>Source {source}</span>}{window && <span>Window {window}</span>}
      <button type="button" className="button secondary" onClick={() => { select(null); set({}, true); }}>Clear filters</button>
    </div>}
    {data.pending || data.error ? <RequestState state={data} /> : !table ? <Empty title="Evidence view unavailable">
      <CoverageAlternative dataset={dataset} reason={data.value?.reason ?? 'This release supplies aggregate evidence only.'} /></Empty>
      : table.total === 0 ? <Empty title="No evidence matches"><p>0 matching records. Change the claim or clear the filters.</p></Empty>
      : <div className={row ? 'evidence-layout has-inspector' : 'evidence-layout'}>
        <section className="analysis-surface"><div className="panel-title"><div><h2>Evidence index</h2>
          <p>{table.total.toLocaleString()} records · {provenance(dataset.label_origin)} · source locators</p></div></div>
          <div className="table-scroll evidence-table" role="region" aria-label="Evidence records" tabIndex={0}>
            <table><thead><tr><th scope="col">Actor / record</th><th scope="col">Claim</th><th scope="col">Label</th><th scope="col">Occurrence</th></tr></thead>
              <tbody>{table.rows.map(item => <tr key={item.id}><th scope="row"><button className="table-action" type="button" aria-pressed={item.id === selected} onClick={() => select(item.id)}>{item.actor}</button>
                <small className="row-note">{item.statement_id ?? 'Code ' + item.id}</small></th>
                <td>{dataset.claims[item.claim_id ?? ''] ?? 'Uncoded'}</td><td>{item.native_label == null ? 'Unavailable' : dataset.labels[item.native_label] ?? item.native_label}</td>
                <td className="date-cell">{item.day ?? 'Unknown'}</td></tr>)}</tbody>
            </table>
          </div>
          <div className="pagination"><span>{table.offset + 1}–{table.offset + table.rows.length} of {table.total}</span>
            <button className="button secondary" disabled={!offset} onClick={() => set({ offset: String(Math.max(0, offset - table.limit)) })}>Previous page</button>
            <button className="button secondary" disabled={offset + table.limit >= table.total} onClick={() => set({ offset: String(offset + table.limit) })}>Next page</button></div>
        </section>
        {row && <aside className="analysis-surface inline-inspector" aria-label="Evidence details"><div className="panel-title"><div><h2>{row.actor}</h2><p>Evidence record {row.id}</p></div>
          <button className="button secondary" type="button" onClick={() => select(null)}>Close</button></div><EvidenceDetail row={row} dataset={dataset} />
          {dataset.graphs.length > 0 && <Link className="read-link inspector-link" to={studioPath('graph', { dataset: dataset.id,
            focus: row.statement_id ? 'statement:' + row.statement_id : 'actor:' + row.actor_id, window })}>Find in graph <ArrowRight size={14} /></Link>}
        </aside>}
      </div>}
  </div>;
}

