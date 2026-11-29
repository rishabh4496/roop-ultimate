import React from 'react';
import { ChevronsLeft, ChevronsRight } from 'lucide-react';

// The optional vertical navigation (Appearance: Navigation > Side rail): the same screens as the
// dock, with labels, collapsible to icons. Plain buttons in a div, so the one `nav` named "Main"
// stays the dock's or this rail's.

export default function NavRail({ items, active, onSelect, collapsed, onToggle }) {
  return (
    <nav className={`sh-rail ${collapsed ? 'is-collapsed' : ''}`} aria-label="Main" data-testid="nav-rail">
      <div className="sh-rail-list">
        {items.map((it) => {
          if (it.sep) return <span key={it.key} className="sh-rail-sep" aria-hidden="true" />;
          const Ico = it.icon;
          return (
            <button key={it.id} type="button" className={`sh-rail-item ${active === it.id ? 'is-active' : ''}`} aria-label={it.label}
              aria-current={active === it.id ? 'page' : undefined} title={collapsed ? `${it.label}${it.kbd ? ` (${it.kbd})` : ''}` : undefined}
              onClick={() => onSelect(it.id, it)} data-testid={`rail-${it.id}`}>
              <Ico size={17} strokeWidth={1.8} aria-hidden="true" />
              {!collapsed && <span className="sh-rail-label">{it.label}</span>}
              {!collapsed && it.kbd && <kbd className="sh-rail-kbd">{it.kbd}</kbd>}
              {it.badge > 0 && <span className="sh-rail-badge" aria-label={`${it.badge} queued`}>{it.badge > 9 ? '9+' : it.badge}</span>}
            </button>
          );
        })}
      </div>
      <button type="button" className="sh-rail-item sh-rail-toggle" onClick={onToggle} aria-label={collapsed ? 'Expand navigation labels' : 'Collapse navigation to icons'}
        aria-pressed={collapsed} data-testid="rail-toggle">
        {collapsed ? <ChevronsRight size={16} aria-hidden="true" /> : <><ChevronsLeft size={16} aria-hidden="true" /><span className="sh-rail-label">Collapse</span></>}
      </button>
    </nav>
  );
}
