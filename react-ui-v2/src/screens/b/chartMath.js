// Pure path/summary math for the SVG charts.

const W = 240;

const finite = (v) => typeof v === 'number' && Number.isFinite(v);

/** Path data for `data` in a W x H box over [lo, hi]. `area` closes each run down to the baseline. */
export function buildPath(data, H, lo, hi, area = false, width = W) {
  const n = data.length;
  if (n < 2 || hi <= lo) return '';
  const x = (i) => (i / (n - 1)) * width;
  const y = (v) => H - Math.min(1, Math.max(0, (v - lo) / (hi - lo))) * H;
  const parts = [];
  let run = [];
  const flush = () => {
    if (run.length) {
      const [first] = run;
      const last = run[run.length - 1];
      const line = run.map(([i, v], k) => `${k ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('');
      parts.push(area ? `${line}L${x(last[0]).toFixed(1)} ${H}L${x(first[0]).toFixed(1)} ${H}Z` : line);
    }
    run = [];
  };
  data.forEach((v, i) => { if (finite(v)) run.push([i, v]); else flush(); });
  flush();
  return parts.join('');
}

export const summarize = (data) => {
  const xs = data.filter(finite);
  if (!xs.length) return null;
  return { last: xs[xs.length - 1], avg: xs.reduce((a, b) => a + b, 0) / xs.length, peak: Math.max(...xs), n: xs.length };
};

