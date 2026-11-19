import { request, words, type Envelope } from './api';
import { signed, type Components, type Lab } from './data';

export const defaults = {
  seed: 617, reobserved_actor_replacements: 0, contribution_multiplier: 1, copies_per_selected_statement: 0,
  missing_fraction: 0, rating_noise_probability: 0, known_change_actors: 0, change_margin: .2,
};
export type Settings = typeof defaults;
type Stage = { id: string; stage: string; before: [string, number] | null; after: [string, number] | null };
export type LiveOutput = {
  parameters: Settings; reference_matched_support_shift: number; counts: Lab['counts']; assessment: Lab['assessment'];
  methods: Record<string, { metrics: { p_ge_1: Components | null } }>; trace: Stage[];
};

export const assessLabel = (status: string) => ({
  evidence_supported_stability: 'Conditional stability', evidence_supported_change: 'Evidence-supported change',
  insufficient_evidence: 'Insufficient evidence', composition_associated_aggregate_change: 'Composition-associated change',
})[status] ?? words(status);

export function executeLab(settings: Settings, signal: AbortSignal) {
  return request<Envelope<LiveOutput>>('/api/v1/laboratory', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(settings), signal,
  });
}
export function Divergence({ rows, label }: { rows: { label: string; value: number | null; reference?: boolean }[]; label: string }) {
  return <div className="diverge-plot" role="group" aria-label={label}>
    {rows.map(row => <div className={row.reference ? 'diverge-row reference-row' : 'diverge-row'} key={row.label}>
      <span>{row.label}</span><div className="diverge-track" aria-hidden="true"><i style={{ left: `${50 + Math.min(row.value ?? 0, 0) * 50}%`,
        width: `${Math.abs(row.value ?? 0) * 50}%` }} /></div>
      <strong className="num">{signed(row.value)}{row.value === null ? '' : ' pp'}</strong>
    </div>)}
    <div className="diverge-row" aria-hidden="true"><div className="diverge-axis"><span>−100</span><span>0</span><span>+100</span></div></div>
  </div>;
}

const components: [string, keyof Components][] = [
  ['Within continuing actors', 'within_overlap'], ['Continuing actor weights', 'weight_overlap'],
  ['Newly observed actors', 'newly_observed'], ['Actors no longer observed', 'no_longer_observed'],
  ['Observed change', 'observed_change'],
];
export function Decomposition({ value }: { value: Components }) {
  return <><Divergence label="Composition components" rows={components.map(([label, key]) => ({ label, value: value[key] }))} />
    <div className="table-scroll" tabIndex={0} role="region" aria-label="Exact decomposition">
      <table><caption>Exact decomposition · percentage points</caption><thead><tr><th scope="col">Term</th><th scope="col">Change, pp</th></tr></thead>
        <tbody>{components.map(([label, key]) => <tr key={key}><th scope="row">{label}</th><td className="num">{signed(value[key], 4)}</td></tr>)}
          <tr><th scope="row">Reconstruction residual</th><td className="num">{value.reconstruction_residual.toExponential(2)}</td></tr></tbody>
      </table>
    </div></>;
}

