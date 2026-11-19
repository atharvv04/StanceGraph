export type Edge = { id: string; source: string; target: string; count: number; native_label: string | null };
export type GraphNode = { id: string; label: string; kind: 'person' | 'organization' | 'claim' };
export type Evidence = {
  id: string; actor_id: string; claim_id: string; day: string; upstream_day: string | null;
  date_correction_source: string | null; date_semantics: string; native_label: string;
  organization: string | null; locator: string; publisher: string | null; source_url: string;
};
export type Slice = {
  id: string; start: string; stop: string; nodes: GraphNode[]; signed: Edge[]; agreement: Edge[];
  visibleClaims: Record<string, { actors: number; codes: number }>; evidence: Evidence[];
};
export type GraphData = {
  id: string; name: string; initial: string; claims: Record<string, string>; labels: Record<string, string>;
  source: string; counts: { actors: number; claims: number; observations: number }; windows: Slice[]; structure: string;
};
export type Metrics = { level_mae: number | null; change_mae: number | null; change_n: number };
export type Bounds = { n: number; contains_reference: number; mean_width: number; transition: { accepted: number } };
export type Evaluation = {
  id: string; name: string; nativeLabels: string[]; scope: string; comparisons: number; blocks: number;
  methods: Record<string, Metrics>; bounds: Record<string, Bounds>;
};
export type Components = {
  first: number; second: number; observed_change: number; within_overlap: number; weight_overlap: number;
  newly_observed: number; no_longer_observed: number; matched_equal_change: number | null; reconstruction_residual: number;
};
export type CaseInfo = {
  id: string; ratings: number; observedWindows: number; strict: Record<string, number>;
  comparison: { months: string[]; observations: number[]; comparable_actors: number;
    equal_actor_decomposition: Components; conditional_change_bounds: Record<string, [number, number]> } | null;
};
export type Trajectory = { endpoint: string; scored_n: number; own_reference: number; cc: number; joint: number };
export type Lab = {
  id: string; name: string; parameters: Record<string, number>; reference: number;
  counts: { first: number; second_raw: number; second_canonical: number };
  methods: Record<string, Components | null>;
  assessment: { status: string; reason: string; interval: [number, number] | null; matched_actors: number; estimate: number | null };
};
export type ReviewData = {
  version: 1; graphs: GraphData[]; evaluations: Evaluation[]; cases: CaseInfo[]; trajectory: Trajectory[]; lab: Lab[];
};

export const methods: Record<string, string> = {
  statement_cc: 'Statement counting', equal_actor_cc: 'Equal-actor counting',
  statement_acc: 'Statement adjustment', joint_acc: 'Joint adjustment', smoothed_actor_cc: 'Carry-forward',
  raw_statements: 'Raw statements', canonical_statements: 'Deduplicated statements', equal_actor: 'Equal actor',
};

export const claimTitle = (id: string) => {
  const short = id.replace(/^\d+ - /, '');
  return short === 'war' ? 'Use of force' : short.charAt(0).toUpperCase() + short.slice(1);
};
export const pp = (value: number | null, digits = 2) => value === null ? 'Unavailable' : (value * 100).toFixed(digits);
export const signed = (value: number | null, digits = 1) =>
  value === null ? 'Unavailable' : (value > 1e-10 ? '+' : '') + pp(Math.abs(value) < 1e-10 ? 0 : value, digits).replace('-', '−');
const dayFormat = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
export const day = (value: string) => dayFormat.format(new Date(value + 'T00:00:00Z'));
export const period = (w: Slice) => {
  const start = new Date(w.start + 'T00:00:00Z');
  const end = new Date(new Date(w.stop + 'T00:00:00Z').getTime() - 86400000);
  const startLabel = start.getUTCFullYear() === end.getUTCFullYear() ? day(w.start).slice(0, -5) : day(w.start);
  return `${startLabel}–${dayFormat.format(end)}`;
};
export const repository = 'https://github.com/atharvv04/StanceGraph';
