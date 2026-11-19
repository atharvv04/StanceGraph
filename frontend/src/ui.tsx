import { ArrowUpRight, ChevronDown, Network } from 'lucide-react';
import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';

export function Brand({ studio = false }: { studio?: boolean }) {
  return <Link to={studio ? '/studio/overview' : '/'} className="brand" aria-label={studio ? 'StanceGraph Studio' : 'StanceGraph Research'}>
    <span className="brand-mark"><Network aria-hidden="true" size={17} strokeWidth={1.6} /></span>
    <span>StanceGraph</span>{studio && <> <span className="brand-studio">Studio</span></>}
  </Link>;
}

export function Source({ href, children }: { href: string; children: ReactNode }) {
  return <a className="source-link" href={href} target="_blank" rel="noreferrer">{children}<ArrowUpRight aria-hidden="true" size={13} /></a>;
}

export function Select({ label, value, onChange, options }: {
  label: string; value: string; onChange: (value: string) => void; options: { value: string; label: string }[];
}) {
  return <label className="select-field"><span>{label}</span><span className="select-wrap">
    <select aria-label={label} value={value} onChange={e => onChange(e.target.value)}>
      {options.map(o => <option value={o.value} key={o.value}>{o.label}</option>)}
    </select><ChevronDown size={14} aria-hidden="true" />
  </span></label>;
}

export function Segments<T extends string>({ label, value, onChange, options }: {
  label: string; value: T; onChange: (value: T) => void; options: { value: T; label: string }[];
}) {
  return <div className="segments" role="group" aria-label={label}>
    {options.map(o => <button key={o.value} type="button" aria-pressed={o.value === value}
      onClick={() => onChange(o.value)}>{o.label}</button>)}
  </div>;
}

export function Empty({ title, children }: { title: string; children: ReactNode }) {
  return <section className="empty-state" aria-live="polite"><h2>{title}</h2><div>{children}</div></section>;
}
