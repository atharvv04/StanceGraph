import { RotateCcw } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { words } from './api';
import { methods, pp, signed } from './data';
import { assessLabel, defaults, executeLab, Decomposition, Divergence, type LiveOutput, type Settings } from './LabResults';
import { PageHead } from './StudioViews';
import { Empty, Select } from './ui';

const presets: Record<string, { label: string; patch: Partial<Settings> }> = {
  baseline: { label: 'Unperturbed fixture', patch: {} },
  duplicates: { label: 'Duplicate evidence', patch: { copies_per_selected_statement: 2, known_change_actors: 4 } },
  composition: { label: 'Speaker replacement', patch: { reobserved_actor_replacements: 3 } },
  contribution: { label: 'Contribution imbalance', patch: { contribution_multiplier: 4 } },
  missing: { label: 'Missing observations', patch: { missing_fraction: .35, known_change_actors: 4 } },
  noise: { label: 'Rating noise', patch: { rating_noise_probability: .25, known_change_actors: 4 } },
  change: { label: 'Injected change', patch: { known_change_actors: 4 } },
};
const fields: { key: keyof Settings; label: string; min: number; max: number; step: number; percent?: boolean }[] = [
  { key: 'contribution_multiplier', label: 'Contribution multiplier', min: 1, max: 6, step: 1 },
  { key: 'reobserved_actor_replacements', label: 'Speaker replacements', min: 0, max: 8, step: 1 },
  { key: 'copies_per_selected_statement', label: 'Copies per eligible statement', min: 0, max: 6, step: 1 },
  { key: 'missing_fraction', label: 'Missing evidence probability', min: 0, max: .90, step: .01, percent: true },
  { key: 'rating_noise_probability', label: 'Rating noise probability', min: 0, max: .6, step: .01, percent: true },
  { key: 'known_change_actors', label: 'Actors with injected change', min: 0, max: 8, step: 1 },
  { key: 'change_margin', label: 'Meaningful-change margin', min: .05, max: .45, step: .01, percent: true },
];
const reasonLabel = (reason: string) => ({
  conditional_equivalence_within_margin: 'The interval falls within the equivalence margin.',
  uncertainty_overlaps_equivalence_margin: 'The interval overlaps the equivalence margin.',
  practical_change_outside_margin: 'The interval clears the meaningful-change margin.',
})[reason] ?? words(reason);

export default function Laboratory() {
  const initial = { ...defaults, ...presets.contribution.patch };
  const [preset, select] = useState('contribution');
  const [settings, edit] = useState<Settings>(initial);
  const [run, setRun] = useState<LiveOutput>();
  const [next, execute] = useState<Settings>(initial);
  const [status, setStatus] = useState('pending');
  const [message, setMessage] = useState('');
  const [traceFilter, setTraceFilter] = useState('');
  const [traceOffset, setTraceOffset] = useState(0);
  const summary = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const controller = new AbortController();
    setStatus('pending');
    executeLab(next, controller.signal).then(({ payload }) => {
      if (!payload) throw new Error('No laboratory result was returned.');
      setRun(payload);
      setTraceOffset(0);
      setStatus('ready');
    }).catch(error => { if (!controller.signal.aborted) { setMessage(error.message); setStatus('error'); } });
    return () => controller.abort();
  }, [next]);
  function load(id: string) {
    const next = { ...defaults, ...presets[id].patch };
    select(id);
    edit(next);
    execute(next);
    setTraceFilter('');
  }
  function update(key: keyof Settings, value: number) {
    select('');
    edit(old => ({ ...old, [key]: value }));
  }
  const dirty = run ? Object.keys(settings).some(k => settings[k as keyof Settings] !== run.parameters[k as keyof Settings]) : false;
  const values = run && Object.fromEntries(Object.entries(run.methods).map(([k, v]) => [k, v.metrics.p_ge_1]));
  const stageCounts = new Map<string, number>();
  for (const item of run?.trace ?? []) stageCounts.set(item.stage, (stageCounts.get(item.stage) ?? 0) + 1);
  const traceRows = run?.trace.filter(stage => !traceFilter || stage.stage === traceFilter) ?? [];
  const tracePageSize = 12;
  const tracePage = traceRows.slice(traceOffset, traceOffset + tracePageSize);
  const heading = run && Object.values(presets).find(p => Object.entries({ ...defaults, ...p.patch })
    .every(([k, v]) => run.parameters[k as keyof Settings] === v))?.label;
  return <div className="analysis-page laboratory-page">
    <PageHead title="Research Laboratory" action={<button className="button secondary" type="button" onClick={() => load('baseline')}>
      <RotateCcw size={14} /> Reset laboratory</button>}>Change how evidence is observed, then compare the same synthetic record across estimators.</PageHead>
    <p className="lab-disclosure"><strong>Synthetic demonstration.</strong> Each run executes the research package’s Python laboratory.</p>
    <div className="lab-grid">
      <section className="preset-panel">
        <div className="panel-title"><div><h2>Perturbation settings</h2><p>Preset or bounded custom run</p></div></div>
        <form className="lab-form" onSubmit={event => { event.preventDefault(); execute({ ...settings }); setTraceFilter(''); }}>
          <Select label="Preset" value={preset} onChange={id => { if (id) load(id); }}
            options={[{ value: '', label: 'Custom combination' }, ...Object.entries(presets).map(([value, v]) => ({ value, label: v.label }))]} />
          {fields.slice(0, 1).map(field => <label className="range-field" key={field.key}>
            <span>{field.label} <output>{field.percent ? pp(settings[field.key], 0) + (field.key === 'change_margin' ? ' pp' : '%') : settings[field.key]}</output></span>
            <input type="range" min={field.min} max={field.max} step={field.step} value={settings[field.key]}
              aria-label={field.label} onChange={event => update(field.key, event.target.valueAsNumber)} />
          </label>)}
          <details className="lab-advanced" open={!matchMedia('(max-width: 680px)').matches}><summary>More perturbations and seed</summary>
          {fields.slice(1).map(field => <label className="range-field" key={field.key}>
            <span>{field.label} <output>{field.percent ? pp(settings[field.key], 0) + (field.key === 'change_margin' ? ' pp' : '%') : settings[field.key]}</output></span>
            <input type="range" min={field.min} max={field.max} step={field.step} value={settings[field.key]}
              aria-label={field.label} onChange={event => update(field.key, event.target.valueAsNumber)} />
          </label>)}
          <label className="field"><span>Random seed</span><input type="number" min={0} max={4294967295} step={1} required value={settings.seed} onChange={e => update('seed', e.target.valueAsNumber || 0)} /></label>
          </details>
          <button className="button primary" type="submit" disabled={status === 'pending'}>{status === 'pending' ? 'Running…' : 'Run laboratory'}</button>
          {dirty && <p className="muted">Settings edited. Run to update the results.</p>}
        </form>
      </section>
      <div className="lab-output" ref={summary} aria-busy={status === 'pending'}>
        {status === 'pending' && <p className="resource-loading" role="status">Executing the Python experiment…</p>}
        {status === 'error' && <Empty title="Laboratory execution unavailable"><p>{message}</p>
          <button className="button secondary" type="button" onClick={() => execute({ ...next })}>Retry execution</button></Empty>}
        {run && values && <>
          <section className="analysis-surface"><div className="panel-title"><div><h2>{heading ?? 'Custom perturbation'}</h2><p>Support change · percentage points · seed {run.parameters.seed}</p></div></div>
            <dl className="run-counts"><div><dt>Before</dt><dd>{run.counts.first} statements</dd></div>
              <div><dt>After, raw</dt><dd>{run.counts.second_raw} statements</dd></div>
              <div><dt>After, deduplicated</dt><dd>{run.counts.second_canonical} statements</dd></div></dl>
            <Divergence label="Synthetic support change estimates" rows={[
              ...Object.entries(values).map(([key, v]) => ({ label: methods[key] ?? key, value: v?.observed_change ?? null })),
              { label: 'Matched-actor estimate', value: values.equal_actor?.matched_equal_change ?? null },
              { label: 'Synthetic reference change', value: run.reference_matched_support_shift, reference: true },
            ]} />
          </section>
          <section className="lab-assessment"><div><h2>Strict transition assessment</h2><strong>{assessLabel(run.assessment.status)}</strong></div>
            <div><p>{reasonLabel(run.assessment.reason)} {run.assessment.matched_actors} continuing actors.</p>
              <p>{run.assessment.interval ? `Reported interval ${signed(run.assessment.interval[0])} to ${signed(run.assessment.interval[1])} pp.` :
                'Interval unavailable.'} Margin ±{pp(run.parameters.change_margin, 0)} pp.</p></div>
          </section>
          {values.equal_actor && <details className="analysis-surface experiment-detail"><summary>Equal-actor decomposition</summary><Decomposition value={values.equal_actor} /></details>}
          <details className="analysis-surface experiment-detail"><summary>Observation trace · {run.trace.length} recorded operations</summary>
            {run.trace.length ? <>
              <div className="trace-summary" aria-label="Recorded operations by type">
                {[...stageCounts].map(([stage, count]) => <button className="trace-summary-row" type="button" key={stage}
                  aria-pressed={traceFilter === stage} onClick={() => { setTraceFilter(traceFilter === stage ? '' : stage); setTraceOffset(0); }}>
                  <span>{words(stage)}</span><span className="trace-track" aria-hidden="true"><i style={{ width: count / run.trace.length * 100 + '%' }} /></span>
                  <strong className="num">{count}</strong></button>)}
              </div>
              <div className="trace-control"><Select label="Operation" value={traceFilter} onChange={value => { setTraceFilter(value); setTraceOffset(0); }}
                options={[{ value: '', label: 'All operations' }, ...[...stageCounts].map(([value, n]) => ({ value, label: words(value) + ' (' + n + ')' }))]} /></div>
              <div className="table-scroll" tabIndex={0} role="region" aria-label="Synthetic observation trace">
                <table><caption>Operations executed by Python. One observation can appear at multiple stages.</caption>
                  <thead><tr><th scope="col">Observation ID</th><th scope="col">Operation</th><th scope="col">Before</th><th scope="col">After</th></tr></thead>
                  <tbody>{tracePage.map(stage => <tr key={stage.stage + stage.id}>
                    <th scope="row" className="num">{stage.id}</th><td>{words(stage.stage)}</td><td>{stage.before?.join(' · ') ?? '—'}</td><td>{stage.after?.join(' · ') ?? '—'}</td></tr>)}</tbody>
                </table>
              </div>
              <div className="pagination" aria-label="Trace records"><span aria-live="polite">
                {traceOffset + 1}–{traceOffset + tracePage.length} of {traceRows.length} operations</span>
                <button type="button" className="button secondary" disabled={!traceOffset} onClick={() => setTraceOffset(traceOffset - tracePageSize)}>Previous records</button>
                <button type="button" className="button secondary" disabled={traceOffset + tracePageSize >= traceRows.length}
                  onClick={() => setTraceOffset(traceOffset + tracePageSize)}>Next records</button></div>
            </> : <p className="panel-caption">This run made no observation-level perturbations.</p>}
          </details>
        </>}
      </div>
    </div>
  </div>;
}

