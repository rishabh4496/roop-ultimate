import React from 'react';
import { Check, LayoutGrid, List, Minus, Search } from 'lucide-react';
import { Meteors } from '../../fx/effects';

// Small controls the ScreensA toolbars share.

export function ViewToggle({ value, onChange, label = 'Layout' }) {
  return (
    <div className="sa-seg" role="group" aria-label={label}>
      <button type="button" className="sa-seg-btn" aria-pressed={value === 'grid'} aria-label="Grid view" title="Grid view" onClick={() => onChange('grid')}><LayoutGrid size={14} /></button>
      <button type="button" className="sa-seg-btn" aria-pressed={value === 'list'} aria-label="List view" title="List view" onClick={() => onChange('list')}><List size={14} /></button>
    </div>
  );
}

export function SizeSlider({ value, onChange, min, max, step = 10, label = 'Thumbnail size' }) {
  return (
    <label className="sa-size" title={label}>
      <span className="sr-only">{label}</span>
      <span aria-hidden="true" className="sa-size-ico sa-size-small" />
      <input type="range" className="range" min={min} max={max} step={step} value={value} aria-label={label}
        onChange={(e) => onChange(Number(e.target.value))} />
      <span aria-hidden="true" className="sa-size-ico sa-size-large" />
    </label>
  );
}

/** A tri-state checkbox as a real button (the cards it sits on are buttons too, so no nested <input>). */
export function CheckBox({ checked, mixed = false, onToggle, label, className = '', testid }) {
  return (
    <button type="button" role="checkbox" aria-checked={mixed ? 'mixed' : !!checked} aria-label={label} data-testid={testid}
      className={`sa-check ${checked || mixed ? 'on' : ''} ${className}`}
      onClick={(e) => { e.stopPropagation(); onToggle(e); }}>
      {mixed ? <Minus size={12} strokeWidth={3} /> : checked ? <Check size={12} strokeWidth={3} /> : null}
    </button>
  );
}

export function SearchBox({ value, onChange, label, placeholder, className = 'w-56' }) {
  return (
    <label className="relative">
      <span className="sr-only">{label}</span>
      <Search size={14} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--fg-faint)]" />
      <input type="search" className={`input !h-9 !pl-8 ${className}`} placeholder={placeholder} value={value} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}

export function Empty({ icon: Icon, title, children, testid }) {
  return (
    <div className="panel relative flex min-h-[260px] flex-col items-center justify-center gap-2 overflow-hidden px-4 text-center" data-testid={testid}>
      <Meteors count={10} />
      <Icon size={30} strokeWidth={1.5} className="relative text-[var(--accent-2)]" />
      <div className="relative text-[15px] font-semibold">{title}</div>
      {children && <div className="relative max-w-md text-[12.5px] text-[var(--fg-dim)]">{children}</div>}
    </div>
  );
}

/** "3 selected" bar with the bulk actions as children. */
export function BulkBar({ count, onClear, children, label = 'selected' }) {
  if (!count) return null;
  return (
    <div className="sa-bulk" role="toolbar" aria-label="Bulk actions" data-testid="bulk-bar">
      <span className="font-mono text-[12px] text-white"><b className="text-[var(--accent-2)]">{count}</b> {label}</span>
      <div className="flex flex-wrap items-center gap-1.5">{children}</div>
      <button type="button" className="btn btn-ghost btn-sm ml-auto" onClick={onClear}>Clear</button>
    </div>
  );
}
