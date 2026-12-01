import cytoscape, { type Core, type ElementDefinition } from 'cytoscape';
import { Crosshair, Minus, Plus, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { claims, datasetApi, provenance, studioPath, useResource, words, type Dataset, type EdgeRecord, type Envelope,
  type EvidenceRow, type GraphPage, type MatrixPage, type NodeRecord, type Page, type Registry, type Window } from './api';
import { period, type Slice } from './data';
import { CoverageAlternative, DatasetSelect, EvidenceDetail, PageHead, RequestState, TextSearch, useDataset } from './StudioViews';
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
const columnLabels: Record<string, string> = {
  organization: 'Organizations', role: 'Roles', person: 'People', account: 'Accounts',
  statement: 'Comments', document: 'Documents', event: 'Events', issue: 'Issues', claim: 'Claims',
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
    const labelAll = data.nodes.length < 24;
    const elements: ElementDefinition[] = data.nodes.map(n => ({
      data: { id: n.id, display: n.kind === 'claim' ? dataset.claims[n.id.slice(6)] ?? n.label : n.label,
        color: kindColor[n.kind] ?? '#526057' }, position: positions.get(n.id),
      classes: [n.kind, ...((labelAll || ['issue', 'role', 'claim'].includes(n.kind)) ? ['labelled'] : []),
        ...(data.projection === 'actor_claim' && n.kind !== 'claim' ? ['actor-lane'] : [])],
    }));
    const guides = new Map<string, number>();
    if (!data.projection.startsWith('actor_')) {
      for (const node of data.nodes) {
        const x = positions.get(node.id)!.x;
        guides.set(node.kind, Math.min(x, guides.get(node.kind) ?? x));
      }
      for (const [kind, x] of guides) {
        elements.push({ data: { id: 'column-guide:' + kind, display: columnLabels[kind] ?? words(kind), color: '#526057' },
          classes: 'column-guide', position: { x, y: -13 }, selectable: false, grabbable: false });
      }
    }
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
        { selector: 'node.labelled, node.focused, node.column-guide', style: { label: 'data(display)' } },
        { selector: '.column-guide', style: { width: 1, height: 1, 'background-opacity': 0, 'font-weight': 600,
          color: '#365647', 'font-size': 14, events: 'no' } },
        { selector: '.actor-lane', style: { 'text-halign': 'left', 'text-margin-x': -5 } },
        { selector: '.issue, .claim, .role, .organization', style: { shape: 'round-rectangle', width: 13, height: 13 } },
        { selector: '.document', style: { shape: 'triangle' } },
        { selector: 'node.focused', style: { 'border-color': '#B9CA9E', 'border-width': 4, 'z-index': 100, 'font-weight': 600 } },
        { selector: 'edge', style: { 'curve-style': 'bezier', width: 'data(weight)', opacity: data.nodes.length > 26 ? .21 : .58, 'line-color': '#64716C' } },
        { selector: 'edge.support', style: { 'line-color': '#365C86' } },
        { selector: 'edge.opposition', style: { 'line-color': '#8D592E', 'line-style': 'dashed' } },
        { selector: 'edge.candidate', style: { 'line-style': 'dotted' } },
        { selector: 'edge.focused', style: { opacity: 1, 'z-index': 10 } },
        { selector: 'edge.unrelated', style: { opacity: .07 } },
        { selector: 'node.unrelated', style: { opacity: .37 } },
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
    const cy = core.current;
    cy.elements().removeClass('focused unrelated');
    const node = cy.getElementById(selected);
    if (!node.length) return;
    const neighborhood = node.closedNeighborhood();
    cy.elements().difference(neighborhood).not('.column-guide').addClass('unrelated');
    node.addClass('focused').connectedEdges().addClass('focused');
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
  const time = window === 'all' || mode === 'operational' ? '' : window;
  if (node.kind === 'claim' || node.kind === 'issue') return { claim: id, window: time };
  if (node.kind === 'statement') return { statement: id, window: time };
  if (node.kind === 'document') return { source: id, window: time };
  if (['person', 'organization'].includes(node.kind) && mode.startsWith('actor_')) return { actor: id, window: time };
  if (node.kind === 'person' || node.kind === 'account') return { actor: id, window: time };
  return {};
}

function Inspector({ dataset, node, mode, window, close, expand, pairClaim }: {
  dataset: Dataset; node: NodeRecord; mode: string; window: string; close: () => void; expand?: () => void; pairClaim?: string;
}) {
  const filters = pairClaim ? { ...evidenceParams(node, mode, window), claim: pairClaim } : evidenceParams(node, mode, window);
  const evidence = useResource<Envelope<Page<EvidenceRow>>>(
    Object.keys(filters).length && mode !== 'operational' ? datasetApi(dataset.id, 'evidence', { ...filters, limit: 3 }) : null);
  const detail = useResource<Envelope<Page<NodeRecord>>>(pairClaim ? null : datasetApi(dataset.id, 'lookup', { mode, window, node: node.id }));
  const related = detail.value?.payload?.relationships ?? [];
  return <aside className="inspector" aria-label="Evidence inspector">
    <div className="instrument-strip">Evidence inspector <button type="button" className="icon-button" onClick={close} aria-label="Close evidence inspector"><X size={16} /></button></div>
    <div className="inspector-main" aria-live="polite">
      <h2>{node.label}</h2><p className="muted">{words(node.kind)} · {mode === 'operational' ? 'Availability-filtered snapshot' : provenance(dataset.label_origin)}</p>
      <p className="claim-definition">{String(node.properties?.proposition ?? dataset.definitions?.[pairClaim ?? node.id.slice(6)] ?? '')}</p>
      {expand && <button type="button" className="button secondary" onClick={expand}>Focus neighbourhood</button>}
      {pairClaim && evidence.value?.payload && <p className="scope-line">{evidence.value.payload.total} matching records in this window</p>}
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

function SignedMatrix({ data, dataset, active, choose }: { data: MatrixPage; dataset: Dataset; active: string;
  choose: (actor: string, claim: string) => void }) {
  const byPair = new Map<string, EdgeRecord[]>();
  const key = (actor: string, claim: string) => JSON.stringify([actor, claim]);
  for (const edge of data.edges) {
    const id = key(edge.source, edge.target);
    byPair.set(id, [...(byPair.get(id) ?? []), edge]);
  }
  return <div className="table-scroll matrix-scroll" tabIndex={0} role="region" aria-label="Signed actor–claim matrix">
    <table className="signed-matrix"><caption>Recorded stance codes in the selected window</caption>
      <thead><tr><th scope="col">Actor</th>{data.claims.map(claim =>
        <th scope="col" key={claim.id} title={claim.label}>{dataset.claims[claim.id.slice(6)] ?? claim.label}</th>)}</tr></thead>
      <tbody>{data.actors.map(actor => <tr key={actor.id}><th scope="row">{actor.label}</th>
        {data.claims.map(claim => {
          const edges = byPair.get(key(actor.id, claim.id));
          if (!edges) return <td key={claim.id} className="matrix-missing"><span aria-hidden="true">·</span><span className="sr-only">No coded observation</span></td>;
          const direction = (edge: EdgeRecord) => dataset.labels[edge.native_label ?? ''];
          const code = (edge: EdgeRecord) => direction(edge) === 'support' ? '+' : direction(edge) === 'opposition' ? '−' : '?';
          const claimName = dataset.claims[claim.id.slice(6)] ?? claim.label;
          const label = edges.map(edge => edge.count == null ? 'Count unavailable' : (direction(edge) ?? 'Label unavailable') + ' ' + edge.count).join(', ');
          return <td key={claim.id}><button type="button" className="matrix-cell" aria-pressed={active === key(actor.id, claim.id.slice(6))}
            aria-label={actor.label + ', ' + claimName + ', ' + label + ' (' + edges.map(edge => code(edge) + (edge.count ?? '')).join(' ') + ')'}
            onClick={() => choose(actor.id, claim.id.slice(6))}>
            {edges.map(edge => <span key={edge.id} className={'matrix-' + (direction(edge) ?? 'unknown')}>{code(edge)}{edge.count ?? ''}</span>)}
          </button></td>;
        })}</tr>)}</tbody>
    </table>
  </div>;
}

export default function GraphExplorer({ registry }: { registry: Registry }) {
  const fallback = registry.datasets.find(d => d.id === 'eder-iraq-commons' && d.graphs.length)?.id ??
    registry.datasets.find(d => d.graphs.length)?.id;
  const { dataset, params, set, change } = useDataset(registry, fallback);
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
  const [mobile] = useState(() => matchMedia('(max-width: 680px)').matches);
  const view = params.get('view');
  const defaultView = mobile ? 'list' : mode === 'actor_claim' && !claim ? 'matrix' : 'network';
  const viewer = view === 'matrix' && mode === 'actor_claim' ? 'matrix'
    : view === 'list' || view === 'network' ? view : !view ? defaultView : 'network';
  const matrixActor = params.get('matrix_actor') ?? '';
  const matrixClaim = params.get('matrix_claim') ?? '';
  const claimOffset = Number(params.get('claim_offset')) || 0;
  const [selected, select] = useState('');
  const [search, setSearch] = useState('');
  const data = useResource<Envelope<GraphPage>>(window && viewer !== 'matrix' ? datasetApi(dataset.id, 'graph', { mode, window, claim, kind, relation, focus, offset, depth }) : null);
  const matrixQuery = useResource<Envelope<MatrixPage>>(window && viewer === 'matrix' ? datasetApi(dataset.id, 'matrix', {
    window, claim, offset, claim_offset: claimOffset, actor: focus.startsWith('actor:') ? focus : '',
  }) : null);
  const matrix = matrixQuery.value?.payload;
  const chosenActor = matrix?.actors.find(node => node.id === matrixActor);
  const nodeSearch = useResource<Envelope<Page<NodeRecord>>>(window && search ? datasetApi(dataset.id, 'lookup', { mode, window, q: search, limit: 40 }) : null);
  const graph = data.value?.payload;
  const active = graph?.nodes.find(n => n.id === (selected || focus));
  const names = useMemo(() => new Map(graph?.nodes.map(n => [n.id, n.label])), [graph]);
  function moveWindow(value: string) {
    select('');
    setSearch('');
    set({ window: value, offset: '', focus: '', depth: '', matrix_actor: '', matrix_claim: '', claim_offset: '' });
  }
  const controls = <><button className="button secondary" disabled={index <= 0} onClick={() => moveWindow(windows[index - 1].id)}>Previous window</button>
    <button className="button secondary" disabled={index >= windows.length - 1} onClick={() => moveWindow(windows[index + 1].id)}>Next window</button></>;
  return <div className="analysis-page graph-page">
    <PageHead title="Graph Explorer" action={dataset.source ? <Source href={dataset.source}>Source dataset</Source> : undefined}>Follow roles, statements and coded claims across the available record.</PageHead>
    <div className="analysis-toolbar">
      <DatasetSelect registry={registry} dataset={dataset} change={id => { select(''); setSearch(''); change(id); }} />
      {mode && <Select label="Graph mode" value={mode} options={dataset.graphs.map(value => ({ value, label: modes[value] }))}
        onChange={value => {
          const key = value.startsWith('actor_') ? 'discursive' : dataset.windows[value] ? value : 'all';
          const compatible = dataset.windows[key]?.some(item => item.id === window);
          select(''); setSearch('');
          set({ mode: value, window: compatible ? window : '', offset: '', focus: '', kind: '', relation: '', depth: '', matrix_actor: '', matrix_claim: '', claim_offset: '' });
        }} />}
      {windows.length > 0 && <Select label="Observation window" value={window} options={windows.map(w => ({ value: w.id, label: windowName(w) }))} onChange={moveWindow} />}
      {canFilterClaim && <Select label="Claim" value={claim} options={claims(dataset)} onChange={v => set({ claim: v, offset: '', focus: '', matrix_actor: '', matrix_claim: '', claim_offset: '' })} />}
    </div>
    {windows.length > 1 && <div className="temporal-strip">
      <div className="timeline-buttons" aria-label="Graph timeline">{windows.map(w => {
        const name = w.id === 'all' ? 'All' : w.start?.slice(0, 7) ?? w.id.slice(0, 7);
        return <button key={w.id} type="button" aria-label={name + ' · ' + windowName(w)} aria-current={window === w.id ? 'date' : undefined}
          title={windowName(w)} onClick={() => moveWindow(w.id)}><i aria-hidden="true" /><span>{name}</span></button>;
      })}</div>
      <div className="timeline-actions">{controls}</div>
    </div>}
    {mode && viewer !== 'matrix' && <details className="graph-filter" open={!mobile}><summary>Search and filters</summary>
      <div className="analysis-toolbar graph-secondary">
      <TextSearch key={dataset.id + mode + window} label="Find actor, role, organization or claim" initial="" onSearch={setSearch} />
      {graph && <><Select label="Entity type" value={kind} options={[{ value: '', label: 'All entity types' }, ...graph.kinds.map(value => ({ value, label: words(value) }))]} onChange={v => set({ kind: v, offset: '' })} />
        {graph.relations.length > 0 && <Select label="Relationship" value={relation} options={[{ value: '', label: 'All relationships' }, ...graph.relations.map(value => ({ value, label: dataset.labels[value] ?? words(value) }))]} onChange={v => set({ relation: v, offset: '' })} />}</>}
    </div></details>}
    {search && viewer !== 'matrix' && <div className="filter-context">
      {nodeSearch.pending || nodeSearch.error ? <RequestState state={nodeSearch} title="Searching entities" /> : <>
        <span>{nodeSearch.value?.payload?.total ?? 0} matching entities</span>
        {nodeSearch.value?.payload?.rows.length ? <Select label="Focus result" value={focus} onChange={v => { select(v); set({ focus: v, claim: '', kind: '', relation: '', offset: '', depth: '' }); }}
          options={[{ value: '', label: 'Choose an entity' }, ...nodeSearch.value.payload.rows.map(n => ({ value: n.id, label: n.label }))]} /> : null}</>}
    </div>}
    {(graph || matrix || mode === 'actor_claim') && <div className="graph-mode-row">
      <div className="view-links">
        {focus && <><button className="button secondary" type="button" onClick={() => set({ focus: '', depth: '', offset: '' })}>Reset focus</button>
          <button className="button secondary" type="button" disabled={depth === 3} onClick={() => set({ depth: String(depth + 1), offset: '' })}>Expand by one hop</button></>}
        {graph && <span className="muted">{graph.window_nodes} nodes / {graph.window_edges} edges in window</span>}
        {matrix && <span className="muted">{matrix.actor_total} actors × {matrix.claim_total} claims in scope</span>}
      </div>
      <Segments label="Graph view" value={viewer} onChange={value => set({ view: value, offset: '', claim_offset: '', matrix_actor: '', matrix_claim: '' })} options={[
        { value: 'network', label: 'Network' }, { value: 'list', label: 'List' }, ...(mode === 'actor_claim' ? [{ value: 'matrix', label: 'Matrix' }] : []),
      ]} />
    </div>}
    {!mode ? <Empty title="Graph unavailable for this dataset"><CoverageAlternative dataset={dataset} reason="This release supplies aggregate evidence for this dataset." />
      {dataset.resources.includes('trajectories') && <p><Link className="read-link" to={studioPath('stance', { dataset: dataset.id })}>Open stance trajectories</Link></p>}</Empty>
      : viewer === 'matrix' ? (matrixQuery.pending || matrixQuery.error ? <RequestState state={matrixQuery} title="Loading signed matrix" />
        : !matrix?.actors.length || !matrix.claims.length ? <Empty title="No matrix cells in this scope"><p>{matrixQuery.value?.reason ?? 'Choose another claim or window, or reset the matrix scope.'}</p>
          <button className="button secondary" onClick={() => set({ claim: '', offset: '', claim_offset: '', focus: '' })}>Reset matrix scope</button></Empty>
        : <div className={'graph-workarea' + (chosenActor ? '' : ' inspector-hidden')}>
          <section className="graph-panel" aria-label="Temporal graph"><div className="instrument-strip">Signed actor–claim matrix</div>
            <div className="graph-legend" aria-label="Matrix legend"><span>+ Support</span><span>− Opposition</span><span>· No coded observation</span><span>? Label unavailable</span></div>
            <SignedMatrix data={matrix} dataset={dataset} active={JSON.stringify([matrixActor, matrixClaim])}
              choose={(matrix_actor, matrix_claim) => set({ matrix_actor, matrix_claim })} />
            <div className="pagination"><span>Actors {matrix.offset + 1}–{matrix.offset + matrix.actors.length} of {matrix.actor_total}</span>
              <button className="button secondary" disabled={!matrix.offset} onClick={() => set({ offset: String(Math.max(0, offset - 16)), matrix_actor: '', matrix_claim: '' })}>Previous actors</button>
              <button className="button secondary" disabled={matrix.offset + matrix.actors.length >= matrix.actor_total} onClick={() => set({ offset: String(offset + 16), matrix_actor: '', matrix_claim: '' })}>Next actors</button></div>
            <div className="pagination"><span>Claims {matrix.claim_offset + 1}–{matrix.claim_offset + matrix.claims.length} of {matrix.claim_total}</span>
              <button className="button secondary" disabled={!matrix.claim_offset} onClick={() => set({ claim_offset: String(Math.max(0, claimOffset - 7)), matrix_actor: '', matrix_claim: '' })}>Previous claims</button>
              <button className="button secondary" disabled={matrix.claim_offset + matrix.claims.length >= matrix.claim_total} onClick={() => set({ claim_offset: String(claimOffset + 7), matrix_actor: '', matrix_claim: '' })}>Next claims</button></div>
          </section>
          {chosenActor && <Inspector dataset={dataset} node={chosenActor} mode={mode} window={window} pairClaim={matrixClaim}
            close={() => set({ matrix_actor: '', matrix_claim: '' })} />}
        </div>)
      : data.pending || data.error ? <RequestState state={data} title="Loading graph window" />
      : !graph?.nodes.length ? <Empty title="No graph observations in this view"><p>{data.value?.reason ? words(data.value.reason) :
        '0 matching nodes. The selected window contains ' + (graph?.window_nodes ?? 0) + ' nodes across all filters.'}</p>
        <button className="button secondary" type="button" onClick={() => set({ kind: '', relation: '', claim: '', offset: '', focus: '' })}>Clear filters</button></Empty>
      : <div className={'graph-workarea' + (active ? '' : ' inspector-hidden')}>
        <section className="graph-panel" aria-label="Temporal graph">
          <div className="instrument-strip"><div>{modes[mode]}</div><span>{graph.nodes.length} of {graph.eligible_nodes} eligible nodes · {graph.edges.length} of {graph.eligible_edges} eligible edges</span></div>
          <div className="graph-legend" aria-label="Graph legend">
            {mode === 'actor_claim' ? <div className="line-legend"><span><i /> Support</span><span><i className="opposition" /> Opposition</span><span>Choose a node to highlight its edges.</span></div>
              : mode.startsWith('actor_') ? <span>{mode === 'actor_agreement' ? 'Agreement' : 'Disagreement'} across coded claims</span>
              : <>{columns.filter(kind => graph.nodes.some(n => n.kind === kind)).map(kind => <span key={kind}>
                <i className="entity-key" style={{ backgroundColor: kindColor[kind] }} />{columnLabels[kind]}</span>)}
                {mode === 'role-chain' && <span>Rating appears on the comment–issue link.</span>}</>}
          </div>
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

