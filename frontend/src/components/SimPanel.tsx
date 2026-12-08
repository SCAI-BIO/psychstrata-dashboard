import type { FeatureSchema } from "../api";
import { parseNumberValue, adherenceCategoryValue } from "../lib/format";
import type { SimValues } from "../types";

interface DoseSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}

/** A labelled dose slider: name + live value on top, full-width track below. */
export function DoseSlider({ label, value, min, max, step, onChange }: DoseSliderProps) {
  return (
    <label className="flex flex-col gap-1.5">
      <div className="flex items-baseline justify-between">
        <span className="text-xs text-slate-500 dark:text-slate-400">{label}</span>
        <span className="text-base font-semibold text-slate-900 dark:text-slate-100">{value}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value ?? 0}
        onChange={(event) => onChange(parseNumberValue(event.target.value))}
        className="w-full accent-slate-900 dark:accent-slate-100"
      />
    </label>
  );
}

interface SimControlsProps {
  values: SimValues;
  onChange: (patch: Partial<SimValues>) => void;
  /**
   * Backend feature schemas. Dose sliders follow the configured min/max/step so
   * they can never offer values the API will reject.
   */
  features?: FeatureSchema[];
  /** Whether to include the Therapeutic Adherence dropdown in the control set. */
  showAdherence?: boolean;
}

type DoseFeatureId = "sertraline_mg" | "lithium_mg" | "quetiapine_mg";

/** Fallback bounds mirror the backend defaults when no schema is supplied. */
const DOSE_FALLBACKS: Record<DoseFeatureId, { min: number; max: number; step: number }> = {
  sertraline_mg: { min: 0, max: 200, step: 5 },
  lithium_mg: { min: 0, max: 1200, step: 50 },
  quetiapine_mg: { min: 0, max: 300, step: 25 }
};

function doseRange(features: FeatureSchema[] | undefined, id: DoseFeatureId) {
  const feature = features?.find((candidate) => candidate.id === id);
  const fallback = DOSE_FALLBACKS[id];
  return {
    min: feature?.min ?? fallback.min,
    max: feature?.max ?? fallback.max,
    step: feature?.step ?? fallback.step
  };
}

/** The shared dose-slider set (Sertraline / Lithium / Quetiapine) + adherence. */
export function SimControls({ values, onChange, features, showAdherence = true }: SimControlsProps) {
  const sertraline = doseRange(features, "sertraline_mg");
  const lithium = doseRange(features, "lithium_mg");
  const quetiapine = doseRange(features, "quetiapine_mg");

  return (
    <div className="space-y-4">
      <DoseSlider
        label="Sertraline Dosage (mg/day)"
        value={values.sertraline_mg ?? 0}
        min={sertraline.min}
        max={sertraline.max}
        step={sertraline.step}
        onChange={(v) => onChange({ sertraline_mg: v })}
      />
      <DoseSlider
        label="Lithium Dosage (mg/day)"
        value={values.lithium_mg ?? 0}
        min={lithium.min}
        max={lithium.max}
        step={lithium.step}
        onChange={(v) => onChange({ lithium_mg: v })}
      />
      <DoseSlider
        label="Quetiapine Augmentation (mg/day)"
        value={values.quetiapine_mg ?? 0}
        min={quetiapine.min}
        max={quetiapine.max}
        step={quetiapine.step}
        onChange={(v) => onChange({ quetiapine_mg: v })}
      />
      {showAdherence && (
        <label className="flex flex-col gap-1.5">
          <span className="text-xs text-slate-500 dark:text-slate-400">Therapeutic Adherence</span>
          <select
            value={String(adherenceCategoryValue(values.adherence_pct))}
            onChange={(event) => onChange({ adherence_pct: parseNumberValue(event.target.value) })}
            className="w-full h-11 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-3 text-sm text-slate-900 dark:text-slate-100 appearance-none focus:outline-none focus:ring-2 focus:ring-blue-500"
>
            <option value="50">Low</option>
            <option value="75">Moderate</option>
            <option value="90">High</option>
          </select>
        </label>
      )}
    </div>
  );
}

interface PredictedImpactProps {
  impactPct: number;
  error?: string | null;
}

/** The blue "Predicted Impact" summary box shown beside the clinician sim. */
export function PredictedImpact({ impactPct, error }: PredictedImpactProps) {
  const sign = impactPct > 0 ? "-" : impactPct < 0 ? "+" : "";
  const magnitude = Math.abs(impactPct).toFixed(1);
  const direction = impactPct > 0 ? "Reduction" : impactPct < 0 ? "Increase" : "Change";

  return (
    <div className="rounded-lg bg-blue-50 dark:bg-blue-950/40 border border-blue-100 dark:border-blue-900/50 px-4 py-3">
      <p className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-200 text-center">Predicted Impact</p>
      <p className="text-sm font-medium text-slate-700 dark:text-slate-300 text-center mt-1">
        {sign}
        {magnitude}% Resistance Risk {direction}
      </p>
      {error && <p className="text-[11px] text-red-600 dark:text-red-400 mt-1 text-center">{error}</p>}
    </div>
  );
}
