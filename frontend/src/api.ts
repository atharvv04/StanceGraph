import { useEffect, useState } from 'react';

export type Envelope<T> = {
  schema_version: string; kind: string; dataset_id: string | null; view: string | null; as_of: string | null;
  state: string; reason: string | null; payload: T | null;
};
export type Window = { id: string; start?: string; stop?: string; label?: string };
export type Dataset = {
  id: string; name: string; title: string; native_scale: string; label_origin: string; license: string;
  limitations: string[]; resources: string[]; graphs: string[]; windows: Record<string, Window[]>;
  labels: Record<string, string>; claims: Record<string, string>; definitions?: Record<string, string>; source?: string;
  unavailable_reason?: string;
};
export type ExperimentEntry = { id: string; title: string; group: string; schema_version: string; kind: string };
export type Registry = { version: number; datasets: Dataset[]; experiments: ExperimentEntry[] };
export type NodeRecord = { id: string; kind: string; label: string; properties?: Record<string, unknown> };
export type EdgeRecord = { id: string; source: string; target: string; kind?: string; count?: number;
  native_label?: string | null; properties?: Record<string, unknown> };
export type GraphPage = { nodes: NodeRecord[]; edges: EdgeRecord[]; window_nodes: number; window_edges: number;
  eligible_nodes: number; eligible_edges: number; page_edges: number; kinds: string[]; relations: string[];
  offset: number; limit: number; projection: string };
export type MatrixPage = { actors: NodeRecord[]; claims: NodeRecord[]; edges: EdgeRecord[];
  actor_total: number; claim_total: number; offset: number; claim_offset: number };
export type Page<T> = { rows: T[]; total: number; offset: number; limit: number; relationships?: EdgeRecord[] };
export type EvidenceRow = { id: string | number; actor_id: string; actor: string; organization?: string | null;
  claim_id?: string | null; day?: string | null; date_semantics?: string; upstream_day?: string | null;
  date_correction_source?: string | null; native_label?: string | null; label_origin?: string | null;
  label_available_on?: string | null; statement_id?: string; locator?: string | null; publisher?: string | null;
  source_url?: string | null; document_id?: string | number; attribution?: string; uncertain_speaker?: boolean;
  published_on?: string | null; available_on?: string | null; retrieved_at?: string | null;
  zero_subtype?: string | null; epsilon_reason?: string | null; provenance_id?: string };
export const words = (key: string) => key.replaceAll('_', ' ').replaceAll('-', ' ');
export const provenance = (key: string) => ({
  ai: 'AI-adjudicated', ai_adjudicated: 'AI-adjudicated', published_human: 'Published human annotation',
  machine: 'Model prediction', human_reviewed_ai: 'Human-reviewed AI', human: 'Human annotation',
})[key] ?? words(key);
export const scale = (dataset: Dataset) => dataset.native_scale === 'ordinal_5' ? 'Ordinal −2 to +2, plus epsilon'
  : dataset.native_scale === 'binary_polarity' ? 'Binary support / opposition' : 'Support / opposition / irrelevant';
export function query(values: Record<string, string | number | undefined>) {
  return new URLSearchParams(Object.entries(values).filter(([, v]) => v !== undefined && v !== '')
    .map(([key, value]) => [key, String(value)])).toString();
}
export const studioPath = (view: string, values: Record<string, string | number | undefined> = {}) =>
  '/studio/' + view + (query(values) ? '?' + query(values) : '');
export const datasetApi = (id: string, route: string, values: Record<string, string | number | undefined> = {}) =>
  '/api/v1/datasets/' + encodeURIComponent(id) + '/' + route + (query(values) ? '?' + query(values) : '');

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof result?.detail === 'string' ? result.detail :
      response.status === 422 ? 'Check the request values and try again.' : 'The analytical service did not return this resource.');
  }
  if (!result || typeof result !== 'object') throw new Error('The analytical service returned an unreadable response.');
  return result as T;
}
const cache = new Map<string, { value: unknown; loaded: number }>();
export function useResource<T>(url: string | null) {
  const [revision, setRevision] = useState(0);
  const [result, set] = useState<{ url: string | null; value?: T; error?: string; pending: boolean }>({ url, pending: true });
  useEffect(() => {
    if (!url) return;
    const found = cache.get(url);
    if (found && Date.now() - found.loaded < 120_000) {
      set({ url, value: found.value as T, pending: false });
      return;
    }
    const controller = new AbortController();
    set({ url, pending: true });
    request<T>(url, { signal: controller.signal }).then(value => {
      if (cache.size >= 32) cache.delete(cache.keys().next().value!);
      cache.set(url, { value, loaded: Date.now() });
      set({ url, value, pending: false });
    }).catch(error => {
      if (!controller.signal.aborted) set({ url, error: error.message, pending: false });
    });
    return () => controller.abort();
  }, [url, revision]);
  return { ...(result.url === url ? result : { value: undefined, error: undefined, pending: Boolean(url) }),
    retry: () => { if (url) cache.delete(url); setRevision(n => n + 1); } };
}

export function claims(dataset: Dataset, all = true) {
  return [...(all ? [{ value: '', label: 'All claims' }] : []),
    ...Object.entries(dataset.claims).map(([value, label]) => ({ value, label }))];
}

