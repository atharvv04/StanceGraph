import { lazy, Suspense, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Link, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { ArrowLeft, ChartNoAxesCombined, FlaskConical, House, ListChecks, Menu, Network, ScanSearch, SlidersHorizontal, X } from 'lucide-react';
import '@fontsource/source-serif-4/latin-400.css';
import '@fontsource/source-serif-4/latin-500.css';
import '@fontsource/source-serif-4/latin-600.css';
import '@fontsource/ibm-plex-sans/latin-400.css';
import '@fontsource/ibm-plex-sans/latin-500.css';
import '@fontsource/ibm-plex-sans/latin-600.css';
import '@fontsource/ibm-plex-sans/latin-700.css';
import '@fontsource/ibm-plex-mono/latin-400.css';
import '@fontsource/ibm-plex-mono/latin-500.css';
import { studioPath, useResource, type Registry } from './api';
import { Evidence, Overview, RequestState } from './StudioViews';
import { Brand } from './ui';
import Research from './Research';
import './style.css';

const Graph = lazy(() => import('./GraphExplorer'));
const Stance = lazy(() => import('./Stance'));
const Measurement = lazy(() => import('./Measurement'));
const Laboratory = lazy(() => import('./Laboratory'));
const Experiments = lazy(() => import('./Experiments'));
const nav = [
  { id: 'overview', label: 'Overview', icon: House },
  { id: 'graph', label: 'Graph Explorer', icon: Network },
  { id: 'stance', label: 'Stance Analysis', icon: ChartNoAxesCombined },
  { id: 'measurement', label: 'Measurement', icon: SlidersHorizontal },
  { id: 'evidence', label: 'Evidence', icon: ScanSearch },
  { id: 'laboratory', label: 'Research Laboratory', icon: FlaskConical },
  { id: 'experiments', label: 'Experiments', icon: ListChecks },
];

function Studio() {
  const { pathname, search } = useLocation();
  const registry = useResource<Registry>('/api/v1/registry');
  const params = new URLSearchParams(search);
  const [menu, setMenu] = useState(false);
  const current = nav.find(item => pathname === '/studio/' + item.id) ?? nav[0];
  function link(id: string) {
    const graphDefault = registry.value?.datasets.find(d => d.id === 'eder-iraq-commons' && d.graphs.length)?.id ??
      registry.value?.datasets.find(d => d.graphs.length)?.id;
    const dataset = params.get('dataset') ?? (current.id === 'graph' ? graphDefault : undefined);
    const claim = params.get('claim') ?? undefined;
    const graphWindow = params.get('window') ?? undefined;
    const window = graphWindow !== 'all' && params.get('mode') !== 'operational' ? graphWindow : undefined;
    return studioPath(id, { dataset, ...(['graph', 'stance', 'evidence'].includes(id) ? { claim, window } : {}) });
  }
  return <div className="studio">
    <a className="skip" href="#studio-main">Skip to analysis</a>
    <header className="studio-top"><Brand studio /><span className="top-divider" />
      <span className="top-context">{current.label}</span>
      <Link className="back-link" to="/"><ArrowLeft size={14} aria-hidden="true" /> Research</Link>
      <button className="icon-button mobile-menu" type="button" onClick={() => setMenu(!menu)}
        aria-label={menu ? 'Close Studio navigation' : 'Open Studio navigation'}
        aria-expanded={menu} aria-controls="studio-navigation">{menu ? <X size={20} /> : <Menu size={20} />}</button>
    </header>
    <aside className={`studio-rail ${menu ? 'is-open' : ''}`} id="studio-navigation">
      <nav aria-label="Studio navigation">{nav.map(({ icon: Icon, id, label }) =>
        <Link key={id} to={link(id)} onClick={() => {
          setMenu(false);
          if (menu) requestAnimationFrame(() => document.getElementById('studio-main')?.focus());
        }} aria-current={current.id === id ? 'page' : undefined}><Icon size={17} aria-hidden="true" />{label}</Link>)}</nav>
      <div className="rail-footer"><span>StanceGraph Studio</span><span>Discourse evidence and evaluation</span></div>
    </aside>
    <main className="studio-main" id="studio-main" tabIndex={-1}>
      {registry.value ? <Suspense fallback={<div className="stage-loading" role="status">Opening analysis…</div>}>
        <Routes>
          <Route index element={<Navigate to="overview" replace />} />
          <Route path="overview" element={<Overview registry={registry.value} />} />
          <Route path="graph" element={<Graph registry={registry.value} />} />
          <Route path="stance" element={<Stance registry={registry.value} />} />
          <Route path="measurement" element={<Measurement registry={registry.value} />} />
          <Route path="evidence" element={<Evidence registry={registry.value} />} />
          <Route path="laboratory" element={<Laboratory />} />
          <Route path="experiments" element={<Experiments registry={registry.value} />} />
          <Route path="*" element={<Navigate to="/studio/overview" replace />} />
        </Routes>
      </Suspense> : <div className="analysis-page"><RequestState state={registry} title="Loading dataset registry" /></div>}
    </main>
  </div>;
}

function App() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
    const screen = nav.find(item => pathname.endsWith('/' + item.id));
    document.title = screen ? screen.label + ' · StanceGraph Studio' : 'StanceGraph · Research';
  }, [pathname]);
  return <Routes><Route path="/" element={<Research />} />
    <Route path="/studio/*" element={<Studio />} /><Route path="*" element={<Navigate to="/" replace />} /></Routes>;
}

createRoot(document.getElementById('root')!).render(<BrowserRouter><App /></BrowserRouter>);

