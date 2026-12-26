import { Field, type FieldProps } from './Field';
import { useDraft } from './hooks';
import { divisions, ratioOf } from './scale';

/** The engraved ticks. Heights are of a 10-unit scale; the strokes stay 1 px. */
export function Scale({ count, major, at }: { count: number; major: number; at: number }) {
  const ticks = Array.from({ length: count + 1 }, (_, i) => ({ passed: i / count <= at + 1e-6, d: `M${i} 0V${i % major === 0 ? 10 : 5}` }));
  const draw = (passed: boolean) => ticks.filter((t) => t.passed === passed).map((t) => t.d).join('');
  return (
    <svg viewBox={`0 0 ${count} 10`} preserveAspectRatio="none" aria-hidden="true">
      <path className="ahead" d={draw(false)} />
      <path className="passed" d={draw(true)} />
    </svg>
  );
}

export interface SliderProps extends Omit<FieldProps, 'changed' | 'onReset'> {
  value: number;
  min: number;
  max: number;
  step?: number;
  /** Marks the default on the scale; away from it the label turns bold and a reset button appears. */
  defaultValue?: number;
  /** The readout. Default: the number with the decimals of `step`. */
  format?: (value: number) => string;
  /** Every step while dragging. Leave it out when only the result matters. */
  onChange?: (value: number) => void;
  /** Once, when the drag or key press ends. */
  onCommit?: (value: number) => void;
}

/** A value on an engraved scale, pointed at by the witness mark. A native range input, so every key works. */
export function Slider({ value, min, max, step = 1, defaultValue, format, onChange, onCommit, layout = 'stack', ...field }: SliderProps) {
  const draft = useDraft(value, onChange, onCommit);
  const decimals = (String(step).split('.')[1] ?? '').length;
  const say = format ?? ((v: number) => v.toFixed(decimals));
  const at = ratioOf(draft.shown, min, max);
  const changed = defaultValue !== undefined && Math.abs(value - defaultValue) > step / 1000;
  const reset = () => { if (defaultValue !== undefined) { onChange?.(defaultValue); onCommit?.(defaultValue); } };
  return (
    <Field {...field} layout={layout} changed={changed} onReset={reset} aside={<output className="figures text-text">{say(draft.shown)}</output>}>
      {(wired) => (
        <div className="barrel">
          <Scale {...divisions(min, max, step)} at={at} />
          {defaultValue !== undefined && <span className="home" style={{ left: `calc(var(--mark) / 2 + (100% - var(--mark)) * ${ratioOf(defaultValue, min, max)})` }} />}
          <input {...wired} type="range" min={min} max={max} step={step} value={draft.shown} aria-valuetext={say(draft.shown)}
            onChange={(e) => draft.edit(e.target.valueAsNumber)} onPointerUp={draft.commit} onPointerCancel={draft.drop} onKeyUp={draft.commit} onBlur={draft.commit} />
        </div>
      )}
    </Field>
  );
}
