import { useId, type ComponentProps, type ReactNode } from 'react';
import { ChevronDown, RotateCcw, Search, X } from 'lucide-react';
import { IconButton } from './Button';
import { useDraft } from './hooks';
import { snap } from './scale';

/** What every labelled control takes. */
export interface FieldProps {
  label: string;
  /** Keep the label for screen readers only, for a control in a toolbar. */
  hideLabel?: boolean;
  /** `row` puts the control beside its label, `stack` under it. */
  layout?: 'row' | 'stack';
  hint?: ReactNode;
  error?: string | null;
  /** Not the default any more: the label is set in bold and, with `onReset`, a reset button appears. */
  changed?: boolean;
  onReset?: () => void;
  disabled?: boolean;
  /** Why it is disabled. Shown under the control. */
  why?: string | null;
  className?: string;
}
/** Spread this on the control inside a Field. */
export interface Wired { id: string; 'aria-labelledby': string; 'aria-describedby'?: string; 'aria-invalid'?: true; disabled?: boolean }

const split = <P extends FieldProps>({ label, hideLabel, layout, hint, error, changed, onReset, disabled, why, className, ...rest }: P) =>
  [{ label, hideLabel, layout, hint, error, changed, onReset, disabled, why, className }, rest] as const;

/** Label, hint, error, changed marker and reset around any control: `<Field label="Range">{(wired) => <MyControl {...wired} />}</Field>`. */
export function Field({ label, hideLabel, layout = 'row', hint, error, changed = false, onReset, disabled, why, className = '', aside, children }: FieldProps & { aside?: ReactNode; children: (wired: Wired) => ReactNode }) {
  const id = useId();
  const note = error || (disabled && why) || hint;
  const wired: Wired = { id, 'aria-labelledby': `${id}l`, ...(note ? { 'aria-describedby': `${id}n` } : {}), ...(error ? { 'aria-invalid': true as const } : {}), ...(disabled ? { disabled } : {}) };
  const words = <label id={`${id}l`} htmlFor={id} className={hideLabel ? 'sr-only' : 'field-label'}>{label}</label>;
  if (hideLabel) return <div className={`field ${className}`} data-bare="">{words}{children(wired)}{note && <span id={`${id}n`} className="sr-only">{note}</span>}</div>;
  return (
    <div className={`field ${className}`} data-layout={layout} data-changed={changed || undefined}>
      {words}
      <div className="field-side">
        {changed && onReset && !disabled && <IconButton icon={RotateCcw} size="sm" label={`Reset ${label}`} onClick={onReset} />}
        {aside}
      </div>
      <div className="field-control">{children(wired)}</div>
      {note && <p id={`${id}n`} className="field-note" data-error={error ? '' : undefined}>{note}</p>}
    </div>
  );
}

type Native<T extends 'input' | 'textarea' | 'select'> = Omit<ComponentProps<T>, keyof FieldProps | 'value' | 'defaultValue' | 'onChange' | 'id'>;

export interface TextInputProps extends FieldProps, Native<'input'> { value: string; onChange?: (value: string) => void; /** On Enter or when it loses focus, if edited. */ onCommit?: (value: string) => void; /** Paths, ids and codes. */ figures?: boolean }
/** One line of text. Stacked under its label by default. */
export function TextInput(props: TextInputProps) {
  const [field, { value, onChange, onCommit, figures, ...input }] = split({ layout: 'stack' as const, ...props });
  const draft = useDraft(value, onChange, onCommit);
  return (
    <Field {...field}>
      {(wired) => <input type="text" autoComplete="off" spellCheck={false} {...input} {...wired} className="slot" data-figures={figures ? '' : undefined} value={draft.shown}
        onChange={(e) => draft.edit(e.target.value)} onBlur={draft.commit} onKeyDown={(e) => { if (e.key === 'Enter') draft.commit(); }} />}
    </Field>
  );
}

export interface NumberInputProps extends FieldProps, Omit<Native<'input'>, 'min' | 'max' | 'step'> { value: number; min?: number; max?: number; step?: number; unit?: string; /** On Enter or when it loses focus, clamped to the range. */ onCommit: (value: number) => void }
/** A number typed in full, then clamped. Arrow keys step it; Escape puts the old value back. */
export function NumberInput(props: NumberInputProps) {
  const [field, { value, min = Number.MIN_SAFE_INTEGER, max = Number.MAX_SAFE_INTEGER, step = 1, unit, onCommit, ...input }] = split(props);
  const draft = useDraft(String(value), undefined, (text) => {
    const typed = Number(text);
    const next = min === Number.MIN_SAFE_INTEGER ? Math.min(max, typed) : snap(typed, min, max, step);
    if (text.trim() && Number.isFinite(typed) && next !== value) onCommit(next);
  });
  return (
    <Field {...field}>
      {(wired) => (
        <span className="flex items-center gap-2">
          <input {...input} {...wired} type="number" className="slot" data-figures="" min={props.min} max={props.max} step={step} value={draft.shown}
            onChange={(e) => draft.edit(e.target.value)} onBlur={draft.commit} onKeyDown={(e) => {
              if (e.key === 'Enter') draft.commit();
              if (e.key === 'Escape') {
                if (draft.shown !== String(value)) { e.preventDefault(); e.stopPropagation(); }
                draft.drop();
              }
            }} />
          {unit && <span className="count">{unit}</span>}
        </span>
      )}
    </Field>
  );
}

export interface Option<V extends string = string> { value: V; label: string; /** Options with the same group sit under its name. */ group?: string; disabled?: boolean }
export interface SelectProps<V extends string> extends FieldProps, Native<'select'> { value: V; options: readonly Option<V>[]; onChange: (value: V) => void }
/** One of many. The browser's own list, so typing a letter and long lists work. A value the list does not have is still shown. */
export function Select<V extends string>(props: SelectProps<V>) {
  const [field, { value, options, onChange, ...select }] = split(props);
  const known = options.some((o) => o.value === value);
  const draw = (o: Option<V>) => <option key={o.value} value={o.value} disabled={o.disabled}>{o.label}</option>;
  const groups = [...new Set(options.map((o) => o.group))];
  return (
    <Field {...field}>
      {(wired) => (
        <span className="pick block">
          <select {...select} {...wired} className="slot" value={value} onChange={(e) => onChange(e.target.value as V)}>
            {!known && <option value={value}>{value || 'None chosen'}</option>}
            {groups.map((g) => (g ? <optgroup key={g} label={g}>{options.filter((o) => o.group === g).map(draw)}</optgroup> : options.filter((o) => !o.group).map(draw)))}
          </select>
          <ChevronDown aria-hidden="true" />
        </span>
      )}
    </Field>
  );
}

export interface SwitchProps extends FieldProps { checked: boolean; onChange: (checked: boolean) => void }
/** On or off, at once. For a choice that waits for a button, use CheckBox. */
export function Switch(props: SwitchProps) {
  const [field, { checked, onChange }] = split(props);
  return <Field {...field}>{(wired) => <button {...wired} type="button" role="switch" className="toggle ml-auto" aria-checked={checked} onClick={() => onChange(!checked)} />}</Field>;
}

export interface CheckBoxProps { label: ReactNode; checked: boolean; onChange: (checked: boolean) => void; /** Some, not all. */ indeterminate?: boolean; disabled?: boolean; className?: string }
/** A tick box with its words beside it. */
export function CheckBox({ label, checked, onChange, indeterminate = false, disabled, className = '' }: CheckBoxProps) {
  return (
    <label className={`tick ${className}`}>
      <input type="checkbox" ref={(el) => { if (el) el.indeterminate = indeterminate; }} checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

export interface SegmentedProps<V extends string> extends FieldProps { value: V; options: readonly { value: V; label: string; disabled?: boolean }[]; onChange: (value: V) => void }
/** One of a few, all in view. Arrow keys move. */
export function Segmented<V extends string>(props: SegmentedProps<V>) {
  const [field, { value, options, onChange }] = split(props);
  return (
    <Field {...field}>
      {({ id, disabled, ...wired }) => (
        <div id={id} {...wired} role="radiogroup" className="positions">
          {options.map((o) => (
            <label key={o.value}><input type="radio" name={`${id}r`} value={o.value} checked={o.value === value} disabled={disabled || o.disabled} onChange={() => onChange(o.value)} />{o.label}</label>
          ))}
        </div>
      )}
    </Field>
  );
}

export interface SearchBoxProps extends Native<'input'> { /** What is searched: "Search faces". */ label: string; value: string; onChange: (value: string) => void; className?: string }
/** A filter over a list. Escape or the cross clears it. */
export function SearchBox({ label, value, onChange, className = '', ...input }: SearchBoxProps) {
  return (
    <div className={`seek ${className}`}>
      <Search aria-hidden="true" />
      <input placeholder={label} autoComplete="off" spellCheck={false} {...input} type="search" className="slot" aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => { if (e.key === 'Escape' && value) { e.preventDefault(); e.stopPropagation(); onChange(''); } }} />
      {value && <IconButton icon={X} size="sm" label="Clear the search" onClick={(e) => { onChange(''); e.currentTarget.parentElement?.querySelector('input')?.focus(); }} />}
    </div>
  );
}
