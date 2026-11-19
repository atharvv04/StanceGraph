import cytoscape, { type Core, type ElementDefinition } from 'cytoscape';
import { Crosshair, Info, Minus, Plus, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { claimTitle, day, period, type Edge, type GraphData, type GraphNode } from './data';
import { Empty, Segments, Select, Source } from './ui';

type Projection = 'signed' | 'agreement' | 'structure';
const modes: { value: Projection; label: string }[] = [
  { value: 'signed', label: 'Actor–claim' }, { value: 'agreement', label: 'Agreement' }, { value: 'structure', label: 'Structure' },
];

function GraphCanvas({ nodes, edges, selected, onSelect, labels, mode }: {
  nodes: GraphNode[]; edges: Edge[]; selected: string; onSelect: (id: string) => void;
  labels: Record<string, string>; mode: Projection;
}) {
  const container = useRef<HTMLDivElement>(null);
  const core = useRef<Core | null>(null);
  const click = useRef(onSelect);
  click.current = onSelect;
  useEffect(() => {
    if (!container.current) return;
    const actors = nodes.filter(n => n.kind !== 'claim');
    const ordered = [...actors].sort((a, b) => {
      const support = (id: string) => edges.some(e => e.source === id && labels[e.native_label ?? ''] === 'support');
      return Number(support(b.id)) - Number(support(a.id)) || a.label.localeCompare(b.label);
    });
    const elements: ElementDefinition[] = nodes.map(node => {
      const i = ordered.findIndex(a => a.id === node.id);
      const position = mode === 'agreement'
        ? { x: 230 + Math.cos(i * Math.PI * 2 / actors.length) * 170, y: 200 + Math.sin(i * Math.PI * 2 / actors.length) * 142 }
        : node.kind === 'claim' ? { x: 460, y: 188 } : { x: 120, y: ordered.length <= 1 ? 188 : 40 + i * (320 / (ordered.length - 1)) };
      return { data: { ...node, display: node.kind === 'claim' ? claimTitle(node.id.slice(6)) : node.label },
        position, classes: node.kind };
    });
    elements.push(...edges.map(e => ({ data: { ...e, weight: 1 + Math.min(3, Math.sqrt(e.count) * .65) },
      classes: labels[e.native_label ?? ''] ?? 'aligned' })));
    const cy = cytoscape({
      container: container.current, elements, layout: { name: 'preset', fit: true, padding: 53 },
      minZoom: .25, maxZoom: 2.2, boxSelectionEnabled: false, autoungrabify: true,
      style: [
        { selector: 'node', style: { 'background-color': '#F3F4EF', 'border-color': '#526057', 'border-width': 1.5,
          width: 16, height: 16, label: 'data(display)', color: '#222823', 'font-family': 'IBM Plex Sans',
          'font-size': 14, 'font-weight': 500, 'text-margin-x': -9, 'text-halign': 'left', 'text-valign': 'center',
          'text-background-opacity': 1, 'text-background-color': '#FAFBF8', 'text-background-padding': '3px' } },
        { selector: '.organization', style: { shape: 'round-rectangle' } },
        { selector: '.claim', style: { shape: 'round-rectangle', width: 144, height: 42,
          'text-margin-x': 0, 'text-halign': 'center', 'text-background-opacity': 0, 'background-color': '#222823',
          'border-color': '#222823', color: '#FFFFFF', 'font-weight': 600, 'text-wrap': 'ellipsis', 'text-max-width': '135px' } },
        { selector: 'edge', style: { 'curve-style': 'bezier', width: 'data(weight)', opacity: .72, 'line-color': '#64716C' } },
        { selector: 'edge.support', style: { 'line-color': '#365C86' } },
        { selector: 'edge.opposition', style: { 'line-color': '#8D592E', 'line-style': 'dashed' } },
        { selector: 'edge.aligned', style: { opacity: .24 } },
        { selector: 'node.focused', style: { 'border-color': '#365647', 'border-width': 3, 'background-color': '#B9CA9E' } },
        { selector: 'node.claim.focused', style: { 'background-color': '#365647', 'border-color': '#365647' } },
        { selector: 'edge.focused', style: { opacity: 1, 'z-index': 10 } },
      ],
    });
    cy.on('tap', 'node', e => click.current(e.target.id()));
    cy.on('tap', 'edge', e => click.current(e.target.data('source')));
    const resize = new ResizeObserver(() => { cy.resize(); cy.fit(cy.elements(), 53); });
    resize.observe(container.current);
    core.current = cy;
    return () => { resize.disconnect(); cy.destroy(); core.current = null; };
  }, [nodes, edges, labels, mode]);
  useEffect(() => {
    const instance = core.current;
    if (!instance) return;
    instance.elements().removeClass('focused');
    const node = instance.getElementById(selected);
    if (node.length) node.addClass('focused').connectedEdges().addClass('focused');
  }, [selected, nodes, edges]);
  function zoom(multiplier: number) {
    const cy = core.current;
    if (cy) cy.zoom({ level: cy.zoom() * multiplier, renderedPosition: { x: cy.width()/2, y: cy.height()/2 } });
  }
  return <>
    <div className="cy" ref={container} aria-hidden="true" />
    <div className="graph-tools" role="group" aria-label="Graph navigation">
      <button type="button" className="icon-button" onClick={() => zoom(1.2)} aria-label="Zoom in"><Plus size={16} /></button>
      <button type="button" className="icon-button" onClick={() => zoom(1/1.2)} aria-label="Zoom out"><Minus size={16} /></button>
      <button type="button" className="icon-button" onClick={() => core.current?.fit(undefined, 53)} aria-label="Fit network"><Crosshair size={16} /></button>
    </div>
  </>;
}

export default function Graph({ data }: { data: GraphData[] }) {
  const [datasetId, setDataset] = useState(data[0].id);
  const dataset = data.find(d => d.id === datasetId) ?? data[0];
  const [date, setDate] = useState(dataset.initial);
  const [claim, setClaim] = useState(Object.keys(dataset.claims)[0]);
  const [mode, setMode] = useState<Projection>('signed');
  const [entity, setEntity] = useState('all');
  const [viewer, setViewer] = useState<'network' | 'list'>(() => window.matchMedia('(max-width: 680px)').matches ? 'list' : 'network');
  const [selection, setSelection] = useState<string | null>(null);
  const [hidden, hideInspector] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const inspector = useRef<HTMLElement>(null);
  const slice = dataset.windows.find(w => w.id === date) ?? dataset.windows[0];
  const drawing = useMemo(() => {
    const allowed = new Set(slice.nodes.filter(n => n.kind === 'claim' || entity === 'all' || n.kind === entity).map(n => n.id));
    const claimKey = `claim:${claim}`;
    const signedEdges = slice.signed.filter(e => e.target === claimKey && allowed.has(e.source));
    const visible = new Set(signedEdges.map(e => e.source));
    if (mode === 'signed' && signedEdges.length) visible.add(claimKey);
    const edges = mode === 'agreement' ? slice.agreement.filter(e => visible.has(e.source) && visible.has(e.target)) : signedEdges;
    return { nodes: slice.nodes.filter(n => visible.has(n.id)), edges };
  }, [slice, claim, entity, mode]);
  const actor = selection && drawing.nodes.some(n => n.id === selection) ? selection
    : (drawing.nodes.find(n => n.id === 'actor:T Blair') ?? drawing.nodes.find(n => n.kind !== 'claim'))?.id ?? '';
  const active = drawing.nodes.find(n => n.id === actor);
  const evidence = slice.evidence.filter(r => r.claim_id === claim && (active?.kind === 'claim' || `actor:${r.actor_id}` === actor));
  const show = (id: string) => {
    setSelection(id);
    hideInspector(false);
    setExpanded(false);
    if (viewer === 'list' && window.matchMedia('(max-width: 680px)').matches) {
      requestAnimationFrame(() => inspector.current?.scrollIntoView({ block: 'start' }));
    }
  };
  const reset = () => { setSelection(null); hideInspector(false); setExpanded(false); };
  const counts = slice.visibleClaims[claim];
  return <div className="analysis-page graph-page">
    <div className="page-head">
      <div><h1>Graph Explorer</h1><p>Trace a coded position to the observation that supports it.</p></div>
      <Source href={dataset.source}>Source dataset</Source>
    </div>
    <div className="analysis-toolbar">
      <Select label="Dataset" value={dataset.id} options={data.map(d => ({ value: d.id,
        label: d.id === 'eder-iraq-commons' ? 'UK Commons · Iraq' : 'German phase-out' }))}
        onChange={id => { const next = data.find(d => d.id === id)!; setDataset(id); setDate(next.initial); setClaim(Object.keys(next.claims)[0]); setEntity('all'); reset(); }} />
      <Select label="Observation window" value={date} options={dataset.windows.map(w => ({ value: w.id, label: period(w) }))}
        onChange={v => { setDate(v); reset(); }} />
      <Select label="Claim" value={claim} options={Object.keys(dataset.claims).map(id => ({ value: id, label: claimTitle(id) }))}
        onChange={v => { setClaim(v); reset(); }} />
      <Select label="Entities" value={entity} options={[{ value: 'all', label: 'All actors' }, { value: 'person', label: 'People' }, { value: 'organization', label: 'Organizations' }]}
        onChange={v => { setEntity(v); reset(); }} />
    </div>
    <div className="graph-mode-row">
      <Segments label="Graph mode" value={mode} options={modes} onChange={v => { setMode(v); reset(); }} />
      {mode !== 'structure' && <Segments label="Graph view" value={viewer} options={[{ value: 'network', label: 'Network' }, { value: 'list', label: 'List' }]} onChange={setViewer} />}
    </div>
    {mode === 'structure' ? <Empty title="Independent structural evidence unavailable">
      <p>This reference release provides stance-coded discourse. Its structural graph resource reports insufficient evidence for independently documented actor ties.</p>
      <button type="button" className="button secondary" onClick={() => setMode('signed')}>Return to actor–claim evidence</button>
    </Empty> : drawing.nodes.length === 0 ? <Empty title="No observations in this view">
      <p>Choose another claim, window or entity filter to see its published codes.</p>
    </Empty> : <div className={`graph-workarea ${hidden ? 'inspector-hidden' : ''}`}>
      <section className="graph-panel" aria-label="Discourse graph">
        <div className="instrument-strip"><div>{mode === 'signed' ? 'Signed actor–claim graph' : 'Actor agreement across claims'}</div>
          <span>{drawing.nodes.filter(n => n.kind !== 'claim').length} of {counts?.actors ?? 0} actors</span></div>
        <div className={`graph-board ${viewer === 'list' ? 'list-board' : ''}`}>
          {viewer === 'network' ? <GraphCanvas nodes={drawing.nodes} edges={drawing.edges} selected={actor}
            onSelect={show} labels={dataset.labels} mode={mode} /> : <div className="node-list">
            {mode === 'agreement' ? <table><caption>Shared codes with {active?.label}</caption>
              <thead><tr><th scope="col">Other actor</th><th scope="col">Shared claim–direction pairs</th></tr></thead>
              <tbody>{drawing.edges.filter(e => e.source === actor || e.target === actor).map(e => {
                const other = drawing.nodes.find(n => n.id === (e.source === actor ? e.target : e.source))!;
                return <tr key={e.id}><th scope="row"><button type="button" className="table-action" onClick={() => show(other.id)}>{other.label}</button></th>
                  <td className="num">{e.count}</td></tr>;
              })}</tbody></table> :
            <table><caption>Binary evidence codes by actor</caption><thead><tr><th scope="col">Actor</th><th scope="col">Support</th><th scope="col">Opposition</th></tr></thead>
              <tbody>{drawing.nodes.filter(n => n.kind !== 'claim').map(n => {
                const records = slice.signed.filter(e => e.source === n.id && e.target === `claim:${claim}`);
                const count = (label: string) => records.filter(e => dataset.labels[e.native_label ?? ''] === label).reduce((sum, e) => sum + e.count, 0);
                return <tr key={n.id}><th scope="row"><button className="table-action" type="button" onClick={() => show(n.id)} aria-pressed={actor === n.id}>{n.label}</button></th>
                  <td className="num">{count('support')}</td><td className="num">{count('opposition')}</td></tr>;
              })}</tbody></table>}
          </div>}
        </div>
        <div className="graph-footer">
          {mode === 'signed' ? <div className="line-legend"><span><i /> Support</span><span><i className="opposition" /> Opposition</span></div>
            : <span>Edge weight counts shared claim and direction pairs.</span>}
          <label className="quick-inspect"><span>Inspect</span><select aria-label="Inspect" value={actor} onChange={e => show(e.target.value)}>
            {drawing.nodes.map(n => <option key={n.id} value={n.id}>{n.kind === 'claim' ? 'Selected claim' : n.label}</option>)}</select></label>
        </div>
      </section>
      {!hidden && <aside className="inspector" ref={inspector} aria-label="Evidence inspector">
        <div className="instrument-strip">Evidence inspector <button type="button" className="icon-button" onClick={() => hideInspector(true)} aria-label="Close evidence inspector"><X size={16} /></button></div>
        <div className="inspector-main" aria-live="polite">
          <h2>{active?.kind === 'claim' ? claimTitle(claim) : active?.label}</h2>
          <p className="muted">{active?.kind === 'claim' ? 'Claim' : evidence[0]?.organization ?? 'Coded actor'} · Published human annotation</p>
          <dl className="inspector-meta"><div><dt>Claim</dt><dd>{claimTitle(claim)}</dd></div>
            <div><dt>Codes in view</dt><dd className="num">{evidence.length}</dd></div></dl>
          <p className="claim-definition">{dataset.claims[claim]}</p>
          {evidence.slice(0, expanded ? evidence.length : 2).map(row => <article className="evidence-row" key={row.id}>
            <div><strong>{dataset.labels[row.native_label] === 'support' ? 'Support' : 'Opposition'}</strong>
              <time dateTime={row.day}>{day(row.day)}</time></div>
            <p>{row.locator}</p>
            <p className="evidence-date-basis">{row.date_semantics === 'debate_occurrence' ? 'Debate date' : 'Recorded news date'}{row.publisher ? ` · ${row.publisher}` : ''}</p>
            <Source href={row.source_url}>Open replication record</Source>
            {row.date_correction_source && <p>Original date {row.upstream_day}. <Source href={row.date_correction_source}>Date correction</Source></p>}
          </article>)}
          {evidence.length > 2 && <button type="button" className="button secondary inspector-more" onClick={() => setExpanded(!expanded)}
            aria-expanded={expanded}>{expanded ? 'Show two records' : `Show all ${evidence.length} records`}</button>}
        </div>
      </aside>}
    </div>}
    <div className="analysis-note"><Info size={16} aria-hidden="true" /><p>Retrospective view of published binary codes. The prototype shows up to ten actors per claim, ranked by coded contributions. Alignment edges reflect expressions on claims.</p></div>
  </div>;
}
