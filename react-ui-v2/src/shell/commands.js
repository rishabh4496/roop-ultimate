// The command palette's commands: everything reachable without an argument. Layout and Preview
// actions are the `roop:layout` / `roop:preview` window events their owners listen for; the rest
// calls the same store actions the buttons do. An action that cannot run right now is listed with
// the reason instead of being hidden.
import { useMemo } from 'react';
import { postJSON } from '@engine/api';
import { sendOnce } from '@engine/sendOnce';
import { useStudio } from '../engine/studio';
import { useRun } from '../engine/run';
import { readiness, buildQueueJob } from '../engine/payload';
import { useFxStore, TRANSITIONS, PALETTES } from '../fx/fxStore';
import { notify } from '../ui/controls';
import { workstation, useWorkstation } from '../ui/workstations';
import { navOf, useShellPrefs, DENSITIES, NAV_MODES, SCALE_MIN, SCALE_MAX, SCALE_STEP } from './prefs';
import { confirmFirst, RESCAN } from '../engine/ask';
import { emit, emitShell } from './events';
import { HINTS } from './shortcuts';

export const GROUP_ORDER = ['Navigate', 'Studio layout', 'Preview', 'Render', 'Appearance', 'Settings', 'Help'];

const STUDIO_WAIT_MS = 600; // the Studio must mount (the screen transition runs first) before it can hear an event

const on = (v) => (v ? 'on' : 'off');

export function useCommands({ screens, screen, go, toggleTerminal }) {
  const studio = useStudio();
  const p = useRun((r) => r.progress);
  const control = useRun((r) => r.control);
  const start = useRun((r) => r.start);
  const fx = useFxStore();
  const prefs = useShellPrefs();
  const style = useWorkstation((s) => s.id);
  const why = readiness(studio);

  return useMemo(() => {
    const toStudio = (name, action) => () => {
      if (screen !== 'studio') { go('studio'); setTimeout(() => emit(name, action), STUDIO_WAIT_MS); } else emit(name, action);
    };
    const cmd = (group, id, label, run, extra = {}) => ({ id, group, label, run, ...extra });
    const list = [];

    // Navigate
    screens.forEach((s) => list.push(cmd('Navigate', `go-${s.id}`, s.label, () => go(s.id), { hint: s.kbd, keywords: ['go', 'open', 'screen'], state: screen === s.id ? 'here' : '' })));
    list.push(cmd('Navigate', 'go-models-readiness', 'Models (Readiness)', () => go('models', 'tab=readiness'), {
      hint: 'Alt M',
      keywords: ['go', 'open', 'screen', 'model center', 'readiness', 'capability', 'integrity'],
    }));

    // Studio layout (Layout listens on `roop:layout`)
    const lay = (id, label, action, extra) => list.push(cmd('Studio layout', id, label, toStudio('roop:layout', action), { keywords: ['studio', 'panels', 'layout'], ...extra }));
    lay('layout-default', 'Layout: default', 'preset:default');
    lay('layout-focus', 'Layout: focus (viewport and timeline only)', 'preset:focus', { hint: HINTS['layout-focus']() });
    lay('layout-theater', 'Layout: theater (largest viewport)', 'preset:theater', { hint: HINTS['layout-theater']() });
    lay('layout-review', 'Layout: review (wider right column)', 'preset:review');
    lay('layout-left', 'Toggle the left panel (cast and media)', 'toggle:left');
    lay('layout-right', 'Toggle the right panel (people, render)', 'toggle:right');
    lay('layout-timeline', 'Toggle the timeline', 'toggle:timeline');
    lay('layout-reset', 'Reset the Studio layout', 'reset');

    // Preview (Preview listens on `roop:preview`)
    const pre = (id, label, action, extra) => list.push(cmd('Preview', id, label, toStudio('roop:preview', action), { keywords: ['viewport', 'preview'], ...extra }));
    pre('pv-swap', 'Show the swap', 'mode:swap');
    pre('pv-original', 'Show the original', 'mode:original');
    pre('pv-compare', 'Compare: wipe original and swap', 'mode:compare');
    pre('pv-quad', 'Compare: four-up', 'mode:quad');
    pre('pv-reference', 'Compare against the reference output', 'mode:reference');
    pre('pv-grid', 'Compare: grid of enhancers, mask engines, swappers or upscalers', 'mode:grid',
      { keywords: ['viewport', 'preview', 'grid', 'enhancer', 'mask', 'swapper', 'upscale'] });
    pre('pv-fit', 'Zoom to fit', 'fit', { hint: HINTS['pv-fit']() });
    pre('pv-100', 'Zoom to 100%', 'zoom100', { hint: HINTS['pv-100']() });
    pre('pv-in', 'Zoom in', 'zoomin', { hint: HINTS['pv-in']() });
    pre('pv-out', 'Zoom out', 'zoomout', { hint: HINTS['pv-out']() });
    pre('pv-guides', 'Toggle guides', 'guides', { hint: HINTS['pv-guides']() });
    pre('pv-fullscreen', 'Full-screen preview', 'fullscreen', { hint: HINTS['pv-fullscreen']() });
    pre('pv-snapshot', 'Save a snapshot of the preview', 'snapshot');

    // Render
    list.push(
      cmd('Render', 'run-start', 'Start render', () => { go('studio'); start(); }, { disabled: p.processing ? 'a render is running' : why || '' }),
      cmd('Render', 'run-queue', 'Add the current setup to the batch', async () => {
        const job = buildQueueJob(studio);
        try { await sendOnce('/api/queue/add', job, (b) => postJSON('/api/queue/add', b)); notify(`Queued “${job.target_name}”`); } catch (e) { notify(e.message, 'error'); }
      }, { disabled: why || '' }),
      cmd('Render', 'run-pause', p.paused ? 'Resume render' : 'Pause render', () => control(p.paused ? 'resume' : 'pause'), { disabled: p.processing ? '' : 'no render is running' }),
      cmd('Render', 'run-stop', 'Stop render', () => control('stop'), { disabled: p.processing ? '' : 'no render is running' }),
      cmd('Render', 'people-scan', 'Scan the clip for people (auto-capture)', async () => {
        if (studio.targetFaces.length && !await confirmFirst(RESCAN)) return;
        go('studio');
        studio.autoCapture();
      }, { disabled: studio.targets.length ? '' : 'no target loaded', keywords: ['faces', 'capture'] }),
    );

    // Appearance
    const app = (id, label, run, extra) => list.push(cmd('Appearance', id, label, run, extra));
    app('terminal', 'Toggle the terminal', toggleTerminal, { hint: HINTS.terminal() });
    PALETTES.forEach((pl) => app(`palette-${pl.id}`, `Palette: ${pl.label}`, () => fx.setFx({ palette: pl.id }), { keywords: ['colour', 'color', 'accent', 'theme'], state: fx.palette === pl.id ? 'current' : '' }));
    TRANSITIONS.forEach((t) => app(`transition-${t.id}`, `Transition: ${t.label}`, () => fx.setFx({ transition: t.id }), { keywords: ['animation', 'screen change'], state: fx.transition === t.id ? 'current' : '' }));
    app('fx-grain', 'Toggle film grain', () => fx.toggleFx('grain'), { state: on(fx.grain) });
    app('fx-sunray', 'Toggle the title light sweep', () => fx.toggleFx('sunray'), { keywords: ['sunray'], state: on(fx.sunray) });
    app('fx-ambient', 'Toggle the 3D horizon', () => fx.toggleFx('ambient'), { keywords: ['background', 'canvas'], state: on(fx.ambient) });
    app('fx-crt', 'Toggle CRT scanlines on the terminal', () => fx.toggleFx('crt'), { state: on(fx.crt) });
    app('perf-mode', 'Performance mode: no horizon, grain, blur or animation', () => prefs.togglePref('performance'), { keywords: ['lite', 'fast', 'gpu', 'effects'], state: on(prefs.performance) });
    app('perf-auto', 'Auto-lite while rendering (drop effects during a render)', () => prefs.togglePref('autoLite'), { keywords: ['performance', 'lite', 'gpu'], state: on(prefs.autoLite) });
    DENSITIES.forEach((d) => app(`density-${d.id}`, `Density: ${d.label}`, () => prefs.setPref({ density: d.id }), { keywords: ['spacing', 'size'], state: prefs.density === d.id ? 'current' : '' }));
    app('scale-up', 'UI scale: larger', () => prefs.setPref({ uiScale: prefs.uiScale + SCALE_STEP }), { disabled: prefs.uiScale >= SCALE_MAX ? `already ${SCALE_MAX}%` : '', keywords: ['zoom', 'font', 'bigger'], state: `${prefs.uiScale}%` });
    app('scale-down', 'UI scale: smaller', () => prefs.setPref({ uiScale: prefs.uiScale - SCALE_STEP }), { disabled: prefs.uiScale <= SCALE_MIN ? `already ${SCALE_MIN}%` : '', keywords: ['zoom', 'font'], state: `${prefs.uiScale}%` });
    app('scale-reset', 'UI scale: reset to 100%', () => prefs.setPref({ uiScale: 100 }), { disabled: prefs.uiScale === 100 ? 'already 100%' : '', keywords: ['zoom', 'font'] });
    const rail = navOf(prefs, workstation(style), window.matchMedia('(min-width: 1280px)').matches);
    NAV_MODES.forEach((m) => app(`nav-${m.id}`, `Navigation: ${m.label}`, () => prefs.setPref({ nav: m.id }), { keywords: ['menu', 'dock', 'rail', 'sidebar'], state: prefs.nav === m.id ? 'current' : '' }));
    app('nav-collapse', 'Collapse or expand the side rail', () => prefs.setPref({ railCollapsed: !rail.collapsed }), { disabled: rail.nav === 'rail' ? '' : 'the side rail is not the navigation', keywords: ['sidebar'] });
    app('statusbar', 'Toggle the status bar', () => prefs.togglePref('statusbar'), { keywords: ['footer', 'telemetry'], state: on(prefs.statusbar) });
    app('prefs-reset', 'Reset appearance and performance preferences', () => { prefs.resetPrefs(); notify('Appearance and performance preferences reset', 'info'); }, { keywords: ['defaults'] });

    // Settings pages (a setting by name is added by the palette while you type)
    const setPage = (id, label, tab, extra) => list.push(cmd('Settings', id, label, () => { window.location.hash = `#/settings?tab=${tab}`; }, extra));
    setPage('settings-engine', 'Engine settings', 'engine', { keywords: ['settings', 'preferences'] });
    setPage('settings-storage', 'Storage', 'storage', { keywords: ['settings', 'disk', 'cache'] });
    setPage('settings-tuning', 'Tuning (benchmark, auto-tune, TensorRT, recognition)', 'tuning', { keywords: ['settings'] });
    setPage('settings-system', 'System and updates', 'system', { keywords: ['settings', 'hardware', 'update'] });

    // Help
    list.push(
      cmd('Help', 'help-shortcuts', 'Keyboard shortcuts', () => emitShell('shortcuts'), { hint: HINTS.shortcuts(), keywords: ['keys', 'hotkeys', 'cheat sheet', 'help'] }),
      cmd('Help', 'help-api', 'API reference (opens the engine docs)', () => window.open('/docs', '_blank', 'noopener'), { keywords: ['docs', 'documentation', 'swagger', 'help'] }),
    );
    return list;
  }, [screens, screen, go, toggleTerminal, studio, p.processing, p.paused, why, start, control, fx, prefs]);
}
