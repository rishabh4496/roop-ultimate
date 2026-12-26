// The choices a setting offers, with what the engine says about each one, joined in one row: can it run, may it be used,
// at which precision, and how much disk its files take.
import type { CatalogModel, DfmEntry, EngineFile, EngineInventory, EngineMeta, ModelCatalog, ModelIntegrity } from '../engine';
import { swapperLabel, type ChoiceStatus } from '../engine';
import { baseName } from '../engine/models/format';
import { CAPABILITY_FAMILIES, RIGHTS_TEXT, choiceState } from '../engine/models/modelCapability';

type MetaList = { [K in keyof EngineMeta]-?: NonNullable<EngineMeta[K]> extends string[] ? K : never }[keyof EngineMeta];
export interface Family { key: string; list: MetaList; title: string; hint: string }
const HINTS: Partial<Record<string, string>> = {
  swap_model: 'Who the face becomes. realswap pairs hyperswap and hififace per face pose.', selected_enhancer: 'Restores detail after the swap.',
  mask_engine: 'What protects hair, hands and things in front of the face.', mask_engine_2: 'Combined with the first mask.', detector_engine: 'Finds the faces.',
  recognizer: 'Tells people apart during a render.', lipsync_model: 'Used when Audio-driven sync is selected in the Studio.', sam2_model_size: 'Used by the tracked Segment Anything mask.',
};
/** The families the engine checks, then the three that are a way of working and have no files of their own. */
export const FAMILIES: readonly Family[] = [
  ...CAPABILITY_FAMILIES.map((f) => ({ ...f, hint: HINTS[f.key] ?? '' })),
  { key: 'restoration_mode', list: 'restoration_modes', title: 'Restoration mode', hint: 'How much work the restorer does.' },
  { key: 'subsample_upscale', list: 'upscale', title: 'Swap resolution', hint: 'The size each face is swapped at.' },
  { key: 'color_transfer_mode', list: 'color_transfer_modes', title: 'Colour match', hint: 'How the swapped face takes the colour of the scene.' },
];
/** These three have no model behind them, so there is nothing to check. */
export const isMode = (family: string) => !CAPABILITY_FAMILIES.some((f) => f.key === family);

export interface Choice {
  id: string; family: string; familyTitle: string; name: string; label: string; state: ChoiceStatus; reason: string; files: EngineFile[];
  rights: string; model: CatalogModel | null; bytes: number | null; dfm: DfmEntry | null;
}
export interface ChoiceInputs { meta: EngineMeta | null | undefined; engines?: EngineInventory; catalog?: ModelCatalog; integrity?: ModelIntegrity; dfm?: readonly DfmEntry[] }

/** The least free of a choice's files decides what may be done with it. '' when it has none. */
export function rightsOf(files: readonly EngineFile[]): string {
  if (!files.length) return '';
  const all = files.map((f) => f.rights ?? 'BLOCKED');
  return RIGHTS_TEXT[['BLOCKED', 'OWNER_LOCAL', 'STRICT_FREE'].find((r) => all.includes(r)) ?? 'BLOCKED'] ?? '';
}

export function choicesOf(family: Family, { meta, engines, catalog, integrity, dfm = [] }: ChoiceInputs): Choice[] {
  const swaps = family.key === 'swap_model';
  const names = [...new Set([...(meta?.[family.list] ?? []).map(String), ...(swaps ? dfm.map((d) => d.key) : [])])];
  const models = Object.values(catalog?.models ?? {});
  return names.map((name) => {
    const own = swaps ? dfm.find((d) => d.key === name) ?? null : null;
    const { state, reason, files } = choiceState(engines, family.key, name);
    const sizes = files.map((f) => integrity?.files?.find((x) => x.file === f.file)?.bytes_total);
    return {
      id: `${family.key}/${name}`, family: family.key, familyTitle: family.title, name, label: own ? own.name : swaps ? swapperLabel(name) : name,
      // An imported DFM is one file in a folder the engine lists: being listed is being installed.
      state: own ? 'ready' : state, reason: own ? '' : reason, files, rights: rightsOf(files), dfm: own,
      model: models.find((m) => files.some((f) => baseName(f.file) === baseName(m.filename))) ?? null,
      bytes: own ? own.bytes : sizes.length && sizes.every((n) => n != null) ? sizes.reduce<number>((n, x) => n + (x ?? 0), 0) : null,
    };
  });
}
