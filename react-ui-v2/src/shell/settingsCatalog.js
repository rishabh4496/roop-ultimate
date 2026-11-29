// The engine settings the palette can jump to by name, read from the engine's own schema
// (app/settings.schema.json, the file Settings renders from: the same `ui_order`, `ui.label`,
// `ui.section`). Only settings that have a UI entry are listed.
import schema from '@schema';

const all = schema.settings || {};
const order = Array.isArray(schema.ui_order) ? schema.ui_order : [];

/** [{ key, label, section }] in the order Settings shows them. */
export const SETTINGS_CATALOG = order
  .filter((k) => all[k]?.ui?.label)
  .map((k) => ({ key: k, label: String(all[k].ui.label), section: String(all[k].ui.section || '') }));
