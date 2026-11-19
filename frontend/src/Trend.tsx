import * as echarts from 'echarts/core';
import { LineChart } from 'echarts/charts';
import { GridComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { useEffect, useRef } from 'react';

echarts.use([LineChart, GridComponent, CanvasRenderer]);
export type Series = { label: string; values: (number | null)[]; x?: number[] };
export default function Trend({ points, series, numeric = false }: { points: string[]; series: Series[]; numeric?: boolean }) {
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!root.current) return;
    const chart = echarts.init(root.current);
    const colors = ['#222823', '#365C86', '#876142'];
    chart.setOption({
      animation: false, textStyle: { fontFamily: 'IBM Plex Sans', color: '#526057' },
      grid: { left: 53, right: 23, top: 21, bottom: 37 },
      xAxis: numeric ? { type: 'value', min: 0, max: 100, interval: 25, axisLabel: { formatter: '{value}%' } } :
        { type: 'category', data: points, axisLine: { lineStyle: { color: '#79867D' } } },
      yAxis: { type: 'value', min: 0, max: 100, interval: 25, axisLabel: { formatter: '{value}%' }, splitLine: { lineStyle: { color: '#D5DAD2' } } },
      series: series.map((s, i) => ({ type: 'line', name: s.label, symbol: ['circle', 'rect', 'diamond'][i] ?? 'triangle',
        symbolSize: 9, itemStyle: { color: colors[i] }, lineStyle: { width: 2, color: colors[i], type: ['solid', 'dashed', 'dotted'][i] },
        connectNulls: false, data: s.values.map((v, j) => numeric ? [100 * (s.x?.[j] ?? 0), v == null ? null : 100 * v] : v == null ? null : 100 * v) })),
    });
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(root.current);
    return () => { observer.disconnect(); chart.dispose(); };
  }, [points, series, numeric]);
  return <><div className="trajectory-legend">{series.map((s, i) => <span key={s.label}><i className={'series-' + i} />{s.label}</span>)}</div>
    <div className="trajectory-chart" ref={root} aria-hidden="true" /></>;
}

