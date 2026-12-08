import { BrainCircuit, LineChart as LineChartIcon, RotateCcw, Save } from "lucide-react";
import { useMemo } from "react";
import type { PredictionResponse } from "../api";
import { Card } from "../components/Card";
import { GeneticsCard } from "../components/cards/GeneticsCard";
import { InsightsCard } from "../components/cards/InsightsCard";
import { RiskCard } from "../components/cards/RiskCard";
import { StatCards, type StatItem } from "../components/cards/StatCards";
import { ShapChart } from "../components/charts/ShapChart";
import { TimeToEventChart } from "../components/charts/TimeToEventChart";
import { PredictedImpact, SimControls } from "../components/SimPanel";
import { patientToFeatures } from "../domain/patient";
import type { DashboardApi } from "../hooks/useDashboard";
import { useScenario } from "../hooks/useScenario";
import { deriveClinical } from "../lib/derive";
import { adherenceCategoryValue, parseNumberValue, phqSeverity } from "../lib/format";
import type { ReadyState, SimValues } from "../types";

interface ClinicianViewProps {
  dashboard: DashboardApi;
  ready: ReadyState;
  prediction: PredictionResponse;
}

export function ClinicianView({ dashboard, ready, prediction }: ClinicianViewProps) {
  const d = deriveClinical(dashboard.featureValues, prediction);

  // ids the backend model knows — routes draft edits to clinical vs extras
  const knownIds = useMemo(() => new Set(ready.features.map((f) => f.id)), [ready.features]);

  // throwaway copy of the patient; sliders edit this, the real patient is untouched
  const { draft, setFeature, reset } = useScenario(dashboard.patient, knownIds);

  // SimControls speaks SimValues, so project the four fields out of the draft…
  const simValues: SimValues = {
    sertraline_mg: draft.clinical.sertraline_mg ?? 0,
    lithium_mg: draft.clinical.lithium_mg ?? 0,
    quetiapine_mg: draft.clinical.quetiapine_mg ?? 0,
    adherence_pct: draft.clinical.adherence_pct ?? 75
  };
  // …and translate its patches back into draft edits
  const patchDraft = (patch: Partial<SimValues>) =>
    (Object.entries(patch) as [keyof SimValues, number][]).forEach(([id, value]) => setFeature(id, value));

  // The time-to-event chart contrasts the patient's original plan with the
  // currently applied one, so the simulated line survives "Calculate" and
  // disappears again once the simulation is reset.
  const baselineRisk = dashboard.baselineRiskProbability ?? d.riskProbability;
  const hasAppliedScenario = dashboard.isSimulationApplied;

  const statItems: StatItem[] = [
    { label: "PHQ-9 Score", value: d.phqScore, caption: phqSeverity(d.phqScore) },
    { label: "Medication Adherence", value: d.adherenceBucket, caption: "Potential for improvement" },
    {
      label: "Medication Load",
      value: d.medicationLoad >= 900 ? "High" : d.medicationLoad >= 400 ? "Medium" : "Low",
      suffix: `(${d.activeAgents} Agents)`,
      caption: d.medicationLoad >= 900 ? "Complex Polypharmacy" : "Current regimen intensity"
    },
    {
      label: "Lithium Level",
      value: d.lithiumDose,
      suffix: "mg/day",
      caption: d.lithiumDose >= 600 ? "Within augmentation range" : "Below therapeutic range"
    }
  ];

  return (
    <div className="space-y-4">
      <section className="grid grid-cols-[5fr_7fr] gap-4">
        <RiskCard riskProbability={d.riskProbability} isHighRisk={d.isHighRisk} />

        <Card
          icon={BrainCircuit}
          title="Probability of Non-Response Over Time (Time-to-Event)"
          action={
            <div className="flex items-center gap-2">
              <button
                type="button"
                 onClick={() => void dashboard.applyScenario(draft)}
                disabled={dashboard.isClinicianImpactSubmitting || dashboard.isClinicianApplySubmitting}
                className="bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 text-xs font-semibold uppercase tracking-wide px-4 py-2 rounded-lg hover:bg-slate-700 dark:hover:bg-slate-300 disabled:opacity-50 transition-colors"
              >
                {dashboard.isClinicianImpactSubmitting ? "Calculating…" : "Calculate"}
              </button>
              <button
                type="button"
                onClick={() => void dashboard.saveCurrentRegimenAsPlan()}
                disabled={dashboard.isPlanSaving || dashboard.currentPatientId === null}
                aria-label={dashboard.isPlanSaving ? "Saving…" : "Save as new treatment plan"}
                title={dashboard.isPlanSaving ? "Saving…" : "Save as new treatment plan"}
                className="flex items-center justify-center w-9 h-9 border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-300 rounded-lg hover:bg-slate-50 dark:hover:bg-slate-600 disabled:opacity-50 transition-colors"
              >
                <Save size={15} />
              </button>
              <button
                type="button"
                onClick={() => {
                  dashboard.resetSimulation();
                  reset();
                }}
                disabled={
                  !dashboard.canResetSimulation ||
                  dashboard.isClinicianApplySubmitting ||
                  dashboard.isClinicianImpactSubmitting
                }
                aria-label="Reset to patient"
                title="Reset to patient"
                className="flex items-center justify-center w-9 h-9 border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-300 rounded-lg hover:bg-slate-50 dark:hover:bg-slate-600 disabled:opacity-50 transition-colors"
              >
                <RotateCcw size={15} />
              </button>
            </div>
          }
        >
          <div className="grid grid-cols-2 gap-6">
            <SimControls values={simValues} onChange={patchDraft} features={ready.features} showAdherence={false} />
            <div className="space-y-4">
              <label className="flex flex-col gap-1.5">
                <span className="text-xs text-slate-500">Therapeutic Adherence</span>
                <select
                  value={String(adherenceCategoryValue(simValues.adherence_pct))}
                  onChange={(e) => patchDraft({ adherence_pct: parseNumberValue(e.target.value) })}
                  className="w-full h-11 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 px-3 text-sm text-slate-900 dark:text-slate-100 appearance-none focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  <option value="50">Low</option>
                  <option value="75">Moderate</option>
                  <option value="90">High</option>
                </select>
              </label>
              <PredictedImpact impactPct={dashboard.clinicianAppliedImpactPct} error={dashboard.clinicianApplyError} />
              {dashboard.planSaveError && (
                <p className="text-xs text-red-600 dark:text-red-400">{dashboard.planSaveError}</p>
              )}
              {!dashboard.planSaveError && dashboard.lastSavedPlan && (
                <p className="text-xs text-emerald-700 dark:text-emerald-400">
                  Saved as a new treatment plan (starts today).
                </p>
              )}
            </div>
          </div>
        </Card>
      </section>

      <InsightsCard
        explanation={ready.explanation}
        isRefreshing={ready.isSummaryRefreshing}
        onRefresh={() => void dashboard.refreshExplanation()}
        error={ready.error}
      />

      <GeneticsCard patient={dashboard.patient} />

      <section className="grid grid-cols-2 gap-4">
        <Card icon={LineChartIcon} title="Risk Factor Analysis (SHAP)">
          <ShapChart shapValues={prediction.shap_values} />
        </Card>
        <Card icon={LineChartIcon} title="Probability of Non-Response Over Time (Time-to-Event)">
          <TimeToEventChart
            currentProbability={baselineRisk}
            simulatedProbability={hasAppliedScenario ? d.riskProbability : null}
          />
        </Card>
      </section>

      <StatCards items={statItems} />
    </div>
  );
}