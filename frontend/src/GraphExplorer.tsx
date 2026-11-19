import cytoscape, { type Core, type ElementDefinition } from 'cytoscape';
import { Crosshair, Minus, Plus, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { claims, datasetApi, provenance, studioPath, useResource, words, type Dataset, type EdgeRecord, type Envelope,
  type EvidenceRow, type GraphPage, type NodeRecord, type Page, type Registry, type Window } from './api';
import { period, type Slice } from './data';
import { DatasetSelect, EvidenceDetail, Metadata, PageHead, RequestState, TextSearch, useDataset } from './StudioViews';
import { Empty, Segments, Select, Source } from './ui';

const modes: Record<string, string> = {
  heterogeneous: 'Heterogeneous', 'role-chain': 'Role to issue', structure: 'Documented structure', operational: 'Operational as of',
  actor_claim: 'Signed actor–claim', actor_agreement: 'Actor agreement', actor_disagreement: 'Actor disagreement',
};
const columns = ['organization', 'role', 'person', 'account', 'statement', 'document', 'event', 'issue', 'claim'];
const kindColor: Record<string, string> = {
  role: '#966b45', person: '#365c86', organization: '#365647', issue: '#222823', claim: '#222823',
  statement: '#694b61', document: '#64716c', event: '#8d592e', account: '#365647',
};

function layout(data: GraphPage) {
  if (data.projection === 'actor_claim') {
    const actors = data.nodes.filter(node => node.kind !== 'claim');
    const claims = data.nodes.filter(node => node.kind === 'claim');
    const lanes = Math.max(1, Math.ceil(actors.length / 22));
    const radius = Math.min(390, Math.max(240, Math.max(actors.length / lanes, claims.length) * 18));
    const left = actors.map((node, i) => [node.id, { x: Math.floor(i / 22) * 49,
      y: lanes === 1 ? 25 + radius * i / Math.max(1, actors.length - 1) : 25 + (i % 22) * (radius / 21) }] as const);
    const right = claims.map((node, i) => [node.id, { x: 375 + (lanes - 1) * 49,
      y: 25 + radius * (claims.length === 1 ? .5 : i / (claims.length - 1)) }] as const);
    return new Map([...left, ...right]);
  }
  const groups = new Map<string, NodeRecord[]>();
  for (const node of data.nodes) groups.set(node.kind, [...(groups.get(node.kind) ?? []), node]);
  const order = [...groups.keys()].sort((a, b) => columns.indexOf(a) - columns.indexOf(b));
  const tallest = Math.max(1, ...[...groups.values()].map(rows => rows.length));
  return new Map(order.flatMap((kind, column) => groups.get(kind)!.map((n, i) => {
    const rows = groups.get(kind)!;
    if (order.length === 1) {
      const track = Math.max(1, Math.ceil(rows.length / 24));
      return [n.id, { x: (i % track) * 160 + Math.cos(i * .82) * 32,
        y: Math.floor(i / track) * 37 + Math.sin(i * .82) * 12 }] as const;
    }
    const laneCount = Math.max(1, Math.ceil(rows.length / 24));
    const laneLength = Math.ceil(rows.length / laneCount);
    return [n.id, { x: column * 145 + Math.floor(i / laneLength) * 32,
      y: 24 + (rows.length <= 1 ? 0.5 : (i % laneLength) / Math.max(1, laneLength - 1)) * Math.min(435, Math.max(245, tallest * 15)) }] as const;
  })));
}

function Canvas({ data, dataset, selected, choose }: {
  data: GraphPage; dataset: Dataset; selected: string; choose: (id: string) => void;
}) {
  const root = useRef<HTMLDivElement>(null);
  const core = useRef<Core | null>(null);
  const click = useRef(choose);
  click.current = choose;
  useEffect(() => {
    if (!root.current) return;
    const positions = layout(data);
    const labelAll = data.nodes.length < 28;
    const elements: ElementDefinition[] = data.nodes.map(n => ({
      data: { id: n.id, display: n.kind === 'claim' ? dataset.claims[n.id.slice(6)] ?? n.label : n.label,
        color: kindColor[n.kind] ?? '#526057' }, position: positions.get(n.id),
      classes: [n.kind, ...((labelAll || ['issue', 'role', 'claim'].includes(n.kind)) ? ['labelled'] : [])],
    }));
    for (const e of data.edges) {
      const direction = e.native_label == null ? '' : dataset.labels[e.native_label];
      elements.push({ data: { id: e.id, source: e.source, target: e.target, weight: 1 + Math.min(2, Math.sqrt(e.count ?? 1) * .5) },
        classes: [direction || (e.kind === 'candidate_attribution' ? 'candidate' : 'untyped')] });
    }
    const cy = cytoscape({
      container: root.current, elements, layout: { name: 'preset', fit: true, padding: 42 }, minZoom: .2, maxZoom: 3,
      boxSelectionEnabled: false, autoungrabify: true,
      style: [
        { selector: 'node', style: { 'background-color': 'data(color)', width: 12, height: 12, color: '#222823',
          'font-family': 'IBM Plex Sans', 'font-size': 11, 'text-valign': 'center', 'text-halign': 'right',
          'text-margin-x': 5, 'text-background-opacity': .93, 'text-background-color': '#FAFBF8',
          'text-wrap': 'ellipsis', 'text-max-width': '106px' } },
        { selector: 'node.labelled, node.focused', style: { label: 'data(display)' } },
        { selector: '.issue, .claim, .role, .organization', style: { shape: 'round-rectangle', width: 13, height: 13 } },
        { selector: '.document', style: { shape: 'triangle' } },
        { selector: 'node.focused', style: { 'border-color': '#B9CA9E', 'border-width': 4, 'z-index': 100, 'font-weight': 600 } },
        { selector: 'edge', style: { 'curve-style': 'bezier', width: 'data(weight)', opacity: data.nodes.length > 26 ? .30 : .65, 'line-color': '#64716C' } },
        { selector: 'edge.support', style: { 'line-color': '#365C86' } },
        { selector: 'edge.opposition', style: { 'line-color': '#8D592E', 'line-style': 'dashed' } },
        { selector: 'edge.candidate', style: { 'line-style': 'dotted' } },
        { selector: 'edge.focused', style: { opacity: 1, 'z-index': 10 } },
      ],
    });
    cy.on('tap', 'node', event => click.current(event.target.id()));
    cy.on('tap', 'edge', event => click.current(event.target.source().id()));
    const observer = new ResizeObserver(() => { cy.resize(); cy.fit(undefined, 42); });
    observer.observe(root.current);
    core.current = cy;
    return () => { observer.disconnect(); cy.destroy(); core.current = null; };
  }, [data, dataset]);
  useEffect(() => {
    if (!core.current) return;
    core.current.elements().removeClass('focused');
    core.current.getElementById(selected).addClass('focused').connectedEdges().addClass('focused');
  }, [data, selected]);
  function zoom(delta: number) {
    const cy = core.current;
    if (cy) cy.zoom({ level: cy.zoom() * delta, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } });
  }
  return <><div className="cy" ref={root} aria-hidden="true" />
    <div className="graph-tools" role="group" aria-label="Graph navigation">
      <button type="button" className="icon-button" onClick={() => zoom(1.2)} aria-label="Zoom in"><Plus size={16} /></button>
      <button type="button" className="icon-button" onClick={() => zoom(1 / 1.2)} aria-label="Zoom out"><Minus size={16} /></button>
      <button type="button" className="icon-button" onClick={() => core.current?.fit(undefined, 42)} aria-label="Fit network"><Crosshair size={16} /></button>
    </div></>;
}

function windowName(window: Window) {
  return window.label ?? (window.start && window.stop ? period(window as Slice) : window.id);
}
function evidenceParams(node: NodeRecord, mode: string, window: string) {
  const id = node.id.slice(node.id.indexOf(':') + 1);
  const time = mode.startsWith('actor_') ? window : '';
  if (node.kind === 'claim' || node.kind === 'issue') return { claim: id, window: time };
  if (node.kind === 'statement') return { statement: id };
  if (node.kind === 'document') return { source: id };
  if (['person', 'organization'].includes(node.kind) && mode.startsWith('actor_')) return { actor: id, window: time };
  if (node.kind === 'person' || node.kind === 'account') return { actor: id };
  return {};
}

function Inspector({ dataset, node, mode, window, close, expand }: {
  dataset: Dataset; node: NodeRecord; mode: string; window: string; close: () => void; expand: () => void;
}) {
  const filters = evidenceParams(node, mode, window);
  const evidence = useResource<Envelope<Page<EvidenceRow>>>(
    Object.keys(filters).length && mode !== 'operational' ? datasetApi(dataset.id, 'evidence', { ...filters, limit: 3 }) : null);
  const detail = useResource<Envelope<Page<NodeRecord>>>(datasetApi(dataset.id, 'lookup', { mode, window, node: node.id }));
  const related = detail.value?.payload?.relationships ?? [];
  return <aside className="inspector" aria-label="Evidence inspector">
    <div className="instrument-strip">Evidence inspector <button type="button" className="icon-button" onClick={close} aria-label="Close evidence inspector"><X size={16} /></button></div>
    <div className="inspector-main" aria-live="polite">
      <h2>{node.label}</h2><p className="muted">{words(node.kind)} · {mode === 'operational' ? 'Availability-filtered snapshot' : provenance(dataset.label_origin)}</p>
      <p className="claim-definition">{String(node.properties?.proposition ?? dataset.definitions?.[node.id.slice(6)] ?? '')}</p>
      <button type="button" className="button secondary" onClick={expand}>Focus neighbourhood</button>
      {related.length > 0 && <details className="node-relations"><summary>{related.length} linked records in this window</summary>
        <ul>{related.slice(0, 16).map(e => <li key={e.id}>{words(e.kind ?? dataset.labels[e.native_label ?? ''] ?? 'edge')}: <span className="num">{e.source} → {e.target}</span>
          {e.properties?.rating != null && <> · Rating {String(e.properties.rating)}</>}
          {e.properties?.epsilon_reason != null && <> · Epsilon ({words(String(e.properties.epsilon_reason))})</>}
          {e.properties?.valid_from != null && <> · Valid from {String(e.properties.valid_from)}</>}
          {e.properties?.valid_until != null && <> through {String(e.properties.valid_until)}</>}
          {e.properties?.observed_on != null && <> · Observed {String(e.properties.observed_on)}</>}</li>)}</ul>
      </details>}
      {mode === 'operational' && <p className="claim-definition">This inspector uses only snapshot relations. Retrospective annotations and evidence listings are separate.</p>}
      {evidence.error && <RequestState state={evidence} />}
      {evidence.value?.payload?.rows.map(row => <details className="evidence-row" key={row.id}>
        <summary>{row.native_label == null ? 'Unrated' : dataset.labels[row.native_label] ?? row.native_label} · {row.day ?? 'Date unknown'}</summary>
        <EvidenceDetail row={row} dataset={dataset} />
      </details>)}
      {Object.keys(filters).length > 0 && mode !== 'operational' &&
        <Link className="read-link" to={studioPath('evidence', { dataset: dataset.id, ...filters })}>Open evidence browser</Link>}
    </div>
  </aside>;
}

export default function GraphExplorer({ registry }: { registry: Registry }) {
  const { dataset, params, set, change } = useDataset(registry, 'eder-iraq-commons');
  const rawMode = params.get('mode') ?? '';
  const mode = dataset.graphs.includes(rawMode) ? rawMode : dataset.graphs[0] ?? '';
  const timeKey = mode.startsWith('actor_') ? 'discursive' : dataset.windows[mode] ? mode : 'all';
  const windows = dataset.windows[timeKey] ?? [];
  const current = windows.find(w => w.id === params.get('window')) ??
    (dataset.id === 'eder-iraq-commons' ? windows.find(w => w.id === '2003-03-01') : null) ??
    (mode === 'operational' ? windows.at(-1) : windows[0]);
  const window = current?.id ?? '';
  const index = windows.findIndex(w => w.id === window);
  const canFilterClaim = ['actor_claim', 'heterogeneous', 'role-chain'].includes(mode);
  const claim = canFilterClaim ? params.get('claim') ?? '' : '';
  const kind = params.get('kind') ?? '';
  const relation = params.get('relation') ?? '';
  const focus = params.get('focus') ?? '';
  const offset = Math.max(0, Number(params.get('offset')) || 0);
  const depth = Math.min(3, Math.max(1, Number(params.get('depth')) || 1));
  const [viewer, setViewer] = useState<'network' | 'list'>(() => matchMedia('(max-width: 680px)').matches ? 'list' : 'network');
  const [selected, select] = useState('');
  const [search, setSearch] = useState('');
  const data = useResource<Envelope<GraphPage>>(window ? datasetApi(dataset.id, 'graph', { mode, window, claim, kind, relation, focus, offset, depth }) : null);
  const nodeSearch = useResource<Envelope<Page<NodeRecord>>>(window && search ? datasetApi(dataset.id, 'lookup', { mode, window, q: search, limit: 40 }) : null);
  const graph = data.value?.payload;
  const active = graph?.nodes.find(n => n.id === (selected || focus));
  const names = useMemo(() => new Map(graph?.nodes.map(n => [n.id, n.label])), [graph]);
  function moveWindow(value: string) {
    select('');
    setSearch('');
    set({ window: value, offset: '', focus: '', depth: '' });
  }
  const controls = <><button className="button secondary" disabled={index <= 0} onClick={() => moveWindow(windows[index - 1].id)}>Previous window</button>
    <button className="button secondary" disabled={index >= windows.length - 1} onClick={() => moveWindow(windows[index + 1].id)}>Next window</button></>;
  return <div className="analysis-page graph-page">
    <PageHead title="Graph Explorer" action={dataset.source ? <Source href={dataset.source}>Source dataset</Source> : undefined}>Follow roles, statements and coded claims across the available record.</PageHead>
    <div className="analysis-toolbar">
      <DatasetSelect registry={registry} dataset={dataset} change={id => { select(''); setSearch(''); change(id); }} />
      {mode && <Select label="Graph mode" value={mode} options={dataset.graphs.map(value => ({ value, label: modes[value] }))}
        onChange={value => { select(''); setSearch(''); set({ mode: value, window: '', offset: '', focus: '', kind: '', relation: '', depth: '' }); }} />}
      {windows.length > 0 && <Select label="Observation window" value={window} options={windows.map(w => ({ value: w.id, label: windowName(w) }))} onChange={moveWindow} />}
      {canFilterClaim && <Select label="Claim" value={claim} options={claims(dataset)} onChange={v => set({ claim: v, offset: '', focus: '' })} />}
    </div>
    {windows.length > 1 && <div className="temporal-strip">
      <div className="timeline-buttons" aria-label="Graph timeline">{windows.map(w => {
        const name = w.id === 'all' ? 'All' : w.start?.slice(0, 7) ?? w.id.slice(0, 7);
        return <button key={w.id} type="button" aria-label={name + ' · ' + windowName(w)} aria-current={window === w.id ? 'date' : undefined}
          title={windowName(w)} onClick={() => moveWindow(w.id)}><i aria-hidden="true" /><span>{name}</span></button>;
      })}</div>
      <div className="timeline-actions">{controls}</div>
    </div>}
    {mode && <details className="graph-filter" open={viewer !== 'list' || !matchMedia('(max-width: 680px)').matches}><summary>Search and filters</summary>
      <div className="analysis-toolbar graph-secondary">
      <TextSearch key={dataset.id + mode + window} label="Find actor, role, organization or claim" initial="" onSearch={setSearch} />
      {graph && <><Select label="Entity type" value={kind} options={[{ value: '', label: 'All entity types' }, ...graph.kinds.map(value => ({ value, label: words(value) }))]} onChange={v => set({ kind: v, offset: '' })} />
        {graph.relations.length > 0 && <Select label="Relationship" value={relation} options={[{ value: '', label: 'All relationships' }, ...graph.relations.map(value => ({ value, label: dataset.labels[value] ?? words(value) }))]} onChange={v => set({ relation: v, offset: '' })} />}</>}
    </div></details>}
    {search && <div className="filter-context">
      {nodeSearch.pending || nodeSearch.error ? <RequestState state={nodeSearch} title="Searching entities" /> : <>
        <span>{nodeSearch.value?.payload?.total ?? 0} matching entities</span>
        {nodeSearch.value?.payload?.rows.length ? <Select label="Focus result" value={focus} onChange={v => { select(v); set({ focus: v, claim: '', kind: '', relation: '', offset: '', depth: '' }); }}
          options={[{ value: '', label: 'Choose an entity' }, ...nodeSearch.value.payload.rows.map(n => ({ value: n.id, label: n.label }))]} /> : null}</>}
    </div>}
    {graph && <div className="graph-mode-row">
      <div className="view-links">
        {focus && <><button className="button secondary" type="button" onClick={() => set({ focus: '', depth: '', offset: '' })}>Reset focus</button>
          <button className="button secondary" type="button" disabled={depth === 3} onClick={() => set({ depth: String(depth + 1), offset: '' })}>Expand by one hop</button></>}
        <span className="muted">{graph.window_nodes} nodes / {graph.window_edges} edges in window</span>
      </div>
      <Segments label="Graph view" value={viewer} onChange={setViewer} options={[{ value: 'network', label: 'Network' }, { value: 'list', label: 'List' }]} />
    </div>}
    {!mode ? <Empty title="Graph unavailable for this dataset"><p>Zurich supplies aggregate reconstruction and trajectories. Its article-level graph is excluded from this distribution.</p>
      <Link className="read-link" to={studioPath('stance', { dataset: dataset.id })}>Open stance trajectories</Link></Empty>
      : data.pending || data.error ? <RequestState state={data} title="Loading graph window" />
      : !graph?.nodes.length ? <Empty title="No graph observations in this view"><p>{data.value?.reason ? words(data.value.reason) : 'Select a different window or clear the current filters.'}</p>
        <button className="button secondary" type="button" onClick={() => set({ kind: '', relation: '', claim: '', offset: '', focus: '' })}>Clear filters</button></Empty>
      : <div className={'graph-workarea' + (active ? '' : ' inspector-hidden')}>
        <section className="graph-panel" aria-label="Temporal graph">
          <div className="instrument-strip"><div>{modes[mode]}</div><span>{graph.nodes.length} of {graph.eligible_nodes} eligible nodes · {graph.edges.length} of {graph.eligible_edges} eligible edges</span></div>
          <div className={viewer === 'list' ? 'graph-board list-board' : 'graph-board'}>
            {viewer === 'network' ? <Canvas data={graph} dataset={dataset} selected={active?.id ?? ''} choose={select} />
              : <div className="node-list table-scroll" tabIndex={0} role="region" aria-label="Graph records">
                <table><caption>Nodes in the rendered subset</caption><thead><tr><th scope="col">Node</th><th scope="col">Type</th><th scope="col">Links in view</th></tr></thead>
                  <tbody>{graph.nodes.map(n => <tr key={n.id}><th scope="row"><button className="table-action" type="button" aria-pressed={active?.id === n.id} onClick={() => select(n.id)}>{n.label}</button></th>
                    <td>{words(n.kind)}</td><td className="num">{graph.edges.filter(e => e.source === n.id || e.target === n.id).length}</td></tr>)}</tbody></table>
                <details><summary>Edge list ({graph.edges.length})</summary>
                  <table><caption>Edges in the rendered subset</caption><thead><tr><th scope="col">Source</th><th scope="col">Target</th><th scope="col">Type</th></tr></thead>
                    <tbody>{graph.edges.map(e => <EdgeTableRow key={e.id} edge={e} names={names} dataset={dataset} />)}</tbody></table>
                </details>
              </div>}
          </div>
          <div className="graph-footer">
            {mode === 'actor_claim' ? <div className="line-legend"><span><i /> Support</span><span><i className="opposition" /> Opposition</span></div>
              : <span>{mode.startsWith('actor_') ? 'Stance-derived edges across claims' : 'Shapes and labels identify entity types'}</span>}
            <label className="quick-inspect"><span>Inspect</span><select aria-label="Inspect" value={active?.id ?? ''} onChange={e => select(e.target.value)}>
              <option value="">Choose a node</option>{graph.nodes.map(n => <option key={n.id} value={n.id}>{n.label}</option>)}</select></label>
          </div>
          {graph.eligible_nodes > graph.limit && <div className="pagination">
            <span>{graph.offset + 1}–{graph.offset + graph.nodes.length} of {graph.eligible_nodes}</span>
            <button className="button secondary" disabled={!offset} onClick={() => set({ offset: String(Math.max(0, offset - graph.limit)) })}>Previous nodes</button>
            <button className="button secondary" disabled={offset + graph.limit >= graph.eligible_nodes} onClick={() => set({ offset: String(offset + graph.limit) })}>Next nodes</button>
          </div>}
        </section>
        {active && <Inspector dataset={dataset} node={active} mode={mode} window={window} close={() => {
          if (focus) set({ focus: '', depth: '' });
          select('');
        }} expand={() => set({ focus: active.id, offset: '', depth: '1' })} />}
      </div>}
    <p className="analysis-note">{mode === 'operational' ? 'Known-by dates gate evidence in each snapshot. Retrospective AI ratings are withheld.'
      : mode === 'structure' ? 'Independently documented relationships and interactions.'
      : 'Retrospective view. Edges from coded agreement or disagreement describe discourse alignment.'}</p>
  </div>;
}

function EdgeTableRow({ edge, names, dataset }: { edge: EdgeRecord; names: Map<string, string>; dataset: Dataset }) {
  return <tr><th scope="row">{names.get(edge.source)}</th><td>{names.get(edge.target)}</td>
    <td>{edge.kind ? words(edge.kind) : dataset.labels[edge.native_label ?? ''] ?? String(edge.count ?? '')}</td></tr>;
}

