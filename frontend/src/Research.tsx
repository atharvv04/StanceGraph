import { ArrowDown, ArrowRight, BookOpen, CodeXml } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { studioPath, useResource } from './api';
import { pp, repository } from './data';
import figure from '../public/quantification-change.png?url';
import { defaults, executeLab, type LiveOutput } from './LabResults';
import { RequestState } from './StudioViews';
import { Brand, Segments, Source } from './ui';

type ResearchSummary = {
  evaluations: { name: string; comparisons: number; blocks: number; equal_actor: number; joint: number }[];
  cases: { id: string; ratings: number; windows: number; insufficient: number }[];
  references: { id: string; name: string; records: number; url: string }[];
};
export default function Research() {
  const summary = useResource<ResearchSummary>('/api/v1/research');
  const data = summary.value;
  const [multiplier, choose] = useState('4');
  const [result, setResult] = useState<LiveOutput | null>(null);
  const [labError, setLabError] = useState('');
  const [activity, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setLabError('');
    executeLab({ ...defaults, contribution_multiplier: Number(multiplier) }, controller.signal)
      .then(response => setResult(response.payload))
      .catch(error => { if (!controller.signal.aborted) setLabError(error.message); });
    return () => controller.abort();
  }, [multiplier, activity]);
  const demo = result?.parameters.contribution_multiplier === Number(multiplier) ? result : null;
  const metrics = demo && [
    { label: 'Count each statement', value: demo.methods.raw_statements.metrics.p_ge_1 },
    { label: 'Weight each speaker equally', value: demo.methods.equal_actor.metrics.p_ge_1 },
  ];
  return <div className="research">
    <a className="skip" href="#research-main">Skip to research</a>
    <header className="research-nav">
      <div className="editorial-width header-inner"><Brand />
        <nav aria-label="Research navigation"><a href="#methods">Methods</a><a href="#findings">Findings</a><a href="#datasets">Datasets</a>
          <Link className="button secondary" to="/studio/overview">Open Studio <ArrowRight size={15} aria-hidden="true" /></Link></nav>
      </div>
    </header>
    <main id="research-main" tabIndex={-1}>
      <section className="editorial-width hero">
        <div className="hero-copy">
          <h1>Measuring what changes in political discourse.</h1>
          <p>When an estimate moves, check who spoke, how often they spoke, and how their stance was measured.</p>
          <a className="read-link" href="#findings">Read the findings <ArrowDown size={15} aria-hidden="true" /></a>
        </div>
        <figure className="opening-figure">
          <div className="dark-figure">
            <div className="figure-title"><h2>One speaker, more statements</h2></div>
            <p className="figure-metric">Synthetic example · support prevalence under two weighting rules</p>
            <Segments label="One speaker’s contribution" value={multiplier} onChange={choose} options={[
              { value: '1', label: 'Original frequency' }, { value: '4', label: 'Four times as often' },
            ]} />
            <div className="hero-bars" role="group" aria-label="Support shown by estimator" aria-live="polite">
              {labError ? <div className="hero-error"><p>{labError}</p><button type="button" className="button secondary" onClick={() => retry(n => n + 1)}>Retry demonstration</button></div>
                : metrics ? metrics.map(({ label, value }, i) => <div className={'hero-bar hbar-' + i} key={label}>
                  <div><span>{label}</span><strong>{value ? pp(value.first, 1) : '—'}% → {value ? pp(value.second, 1) : '—'}%</strong></div>
                  <div className="hero-track" aria-hidden="true"><i style={{ width: pp(value?.second ?? 0, 2) + '%' }} /></div>
                </div>) : <p role="status">Running the synthetic example…</p>}
              {metrics && <div className="hero-axis" aria-hidden="true"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>}
            </div>
            <div className="figure-scope"><span>{demo ? demo.counts.first + ' → ' + demo.counts.second_raw + ' statements' : 'Synthetic contribution experiment'}</span><span>Same speakers and ratings</span></div>
          </div>
          <figcaption><span>Figure 1.</span> The same synthetic speakers take the same positions. One speaker contributes more records. Both values come from the Python laboratory. <Link to="/studio/laboratory">Run the experiment <ArrowRight size={13} aria-hidden="true" /></Link></figcaption>
        </figure>
      </section>
      <div className="editorial-width article-index" aria-label="On this page">
        <span>In this study</span><a href="#methods">Measurement</a><a href="#findings">Evaluation</a><a href="#datasets">Corpora</a><a href="#reproduce">Reproduction</a>
      </div>
      <section className="editorial-width editorial-section" id="methods">
        <h2>Follow the evidence.</h2>
        <div className="editorial-body">
          <p className="editorial-lead">Different speakers, repeated evidence and uneven contribution frequencies each change what an aggregate describes.</p>
          <p>StanceGraph traces a role and person to their dated comment, preserves the rating attached to each issue, and records where the evidence came from. That representation connects aggregate changes to the actual observation window.</p>
          <figure className="model-figure"><ol aria-label="Evidence model">
            {['Role', 'Person', 'Comment', 'Rating', 'Issue'].map((step, i, all) => <li key={step}>
              <span>{step}</span>{i < all.length - 1 && <ArrowRight size={15} aria-hidden="true" />}</li>)}
          </ol><figcaption>Figure 2. Role validity, occurrence and availability have separate dates. The rating belongs to the statement–issue relationship.{' '}
            <Link to={studioPath('graph', { dataset: 'cjp', mode: 'role-chain', claim: 'vote' })}>Inspect the CJP electoral-roll graph</Link></figcaption></figure>
          <p>The evaluation compares counting and classification-error correction with equal-actor and continuing-cohort estimates. Missing-evidence bounds state the assumed share explicitly.</p>
        </div>
      </section>
      <section className="editorial-width editorial-section" id="findings">
        <h2>Correction can amplify error.</h2>
        <div className="editorial-body">
          <p className="editorial-lead">In Zurich, joint adjustment moved the estimates farther from the paired human-coded reference than equal-actor counting did.</p>
          <p>The Eder result depends on the classifier. Joint adjustment reduced change error with TF-IDF and increased it with DeBERTa. Eder is exploratory reuse. The Zurich comparison holds out later years.</p>
          {data ? <div className="table-scroll" tabIndex={0} role="region" aria-label="Comparative errors">
            <table><caption>Change error against the fixed clean roster, pp</caption><thead><tr><th scope="col">Evaluation</th><th scope="col">Comparisons / claims</th><th scope="col">Equal actor</th><th scope="col">Joint</th></tr></thead>
              <tbody>{data.evaluations.map(e => <tr key={e.name}><th scope="row">{e.name}</th><td className="num">{e.comparisons} / {e.blocks}</td>
                <td className="num">{pp(e.equal_actor)}</td><td className="num">{pp(e.joint)}</td></tr>)}</tbody>
            </table></div> : <RequestState state={summary} title="Loading measured results" />}
          <details className="original-figure"><summary>View the six-method research figure</summary>
            <figure><img src={figure} width={2790} height={1140} loading="lazy"
              alt="Joint adjustment had higher change error than equal-actor counting in three of four evaluation frames." />
              <figcaption>Change MAE in percentage points for four evaluation frames. <Source href={repository + '/blob/main/scripts/figures_final_research.py'}>Figure reproduction script</Source></figcaption>
            </figure>
          </details>
          <Link className="read-link" to={studioPath('measurement', { dataset: 'angst-zurich-transport', evaluation: 'angst_actual', estimand: 'fixed_clean_roster' })}>Inspect the paired Zurich evaluation <ArrowRight size={15} aria-hidden="true" /></Link>
        </div>
      </section>
      <section className="editorial-width editorial-section" id="datasets">
        <h2>What was observed.</h2>
        <div className="editorial-body"><p className="editorial-lead">Published human-coded corpora anchor reconstruction. The Indian case studies trace original evidence and the limits of its coverage.</p>
          {data ? <dl className="corpus-list">
            {data.references.map(ref => <div key={ref.id}><dt>{ref.name}</dt>
              <dd>Published human annotations · {ref.records.toLocaleString('en-US')} imported records · binary polarity</dd>
              <dd><Source href={ref.url}>Replication material</Source>{' '}
                <Link className="read-link" to={ref.id === 'eder-iraq-commons' ? studioPath('experiments', { experiment: 'eder_tfidf_actual' }) : studioPath('graph', { dataset: ref.id, mode: 'actor_claim', view: 'matrix' })}>
                  {ref.id === 'eder-iraq-commons' ? 'Inspect the Commons evaluation' : 'Explore the signed matrix'}</Link></dd></div>)}
            <div><dt>Zurich sustainable transport</dt><dd>Paired published human codes and automated predictions. Native labels are support, opposition and irrelevant.</dd>
              <dd><Source href="https://doi.org/10.5281/zenodo.14713808">Replication material</Source>{' '}
                <Link className="read-link" to={studioPath('stance', { dataset: 'angst-zurich-transport', claim: 'more_biking', windowPolicy: 'fixed_calendar' })}>Compare the cycling trajectory</Link></dd></div>
            {data.cases.map(c => <div key={c.id}><dt>{c.id.toUpperCase()} case study</dt>
              <dd>{c.ratings} occurrence-dated AI-adjudicated ratings across {c.windows} issue-months. All {c.insufficient} strict comparisons returned insufficient evidence.</dd>
              <dd><Link className="read-link" to={studioPath('overview', { dataset: c.id })}>Inspect {c.id.toUpperCase()} coverage</Link></dd></div>)}
          </dl> : <RequestState state={summary} title="Loading cohort coverage" />}
        </div>
      </section>
      <section className="reproduce" id="reproduce"><div className="editorial-width editorial-section">
        <h2>Make the comparison reproducible.</h2>
        <div className="editorial-body">
          <p>StanceGraph measures recorded discourse under declared sampling and annotation conditions. Official party positions require independent evidence. Sparse coverage, classifier error and wider windows can change what an apparent transition means.</p>
          <p>Open the frozen evaluations, inspect who and what was counted, or run a controlled perturbation against the same synthetic reference.</p>
          <div className="read-actions"><Source href={repository}><CodeXml size={16} aria-hidden="true" /> Source code</Source>
            <Link className="read-link" to="/studio/experiments"><BookOpen size={15} aria-hidden="true" /> Frozen experiments <ArrowRight size={15} aria-hidden="true" /></Link></div>
        </div></div>
      </section>
    </main>
    <footer className="editorial-width footer"><Brand /><span>Research on political discourse and measurement</span><a href="#research-main">Back to top</a></footer>
  </div>;
}

