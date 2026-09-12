import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import type { ClassificationResult, TrainMetrics } from "@/lib/classifier";

interface MetricsPanelProps {
  result: ClassificationResult | null;
  beforeAccuracy: number | null;
  afterAccuracy: number | null;
  trainMetrics: TrainMetrics | null;
  isTraining: boolean;
  trainProgress: number;
}

export function MetricsPanel({
  result,
  beforeAccuracy,
  afterAccuracy,
  trainMetrics,
  isTraining,
  trainProgress,
}: MetricsPanelProps) {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>Classificação</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          {result ? (
            <>
              <div>
                <p className="text-sm text-[var(--color-muted-foreground)]">
                  Rótulo previsto
                </p>
                <p className="text-2xl font-semibold">{result.labelName}</p>
              </div>
              <div>
                <div className="mb-1 flex justify-between text-sm">
                  <span>Confiança</span>
                  <span>{(result.confidence * 100).toFixed(1)}%</span>
                </div>
                <Progress value={result.confidence * 100} />
              </div>
              <div className="space-y-1">
                <p className="text-xs font-medium text-[var(--color-muted-foreground)]">
                  Scores por rótulo
                </p>
                {Object.entries(result.scores)
                  .sort(([, a], [, b]) => b - a)
                  .slice(0, 4)
                  .map(([id, score]) => (
                    <div key={id} className="flex justify-between text-xs">
                      <span className="truncate">{id.replace(/_/g, " ")}</span>
                      <span>{score.toFixed(2)}</span>
                    </div>
                  ))}
              </div>
            </>
          ) : (
            <p className="text-sm text-[var(--color-muted-foreground)]">
              Cole um texto ou selecione um exemplo para classificar.
            </p>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Métricas de fine-tune</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          {isTraining && (
            <div>
              <div className="mb-1 flex justify-between text-sm">
                <span>Treinando LoRA…</span>
                <span>{trainProgress}%</span>
              </div>
              <Progress value={trainProgress} />
            </div>
          )}

          <div className="grid grid-cols-2 gap-3 text-sm">
            <Metric label="Acurácia (antes)" value={formatPct(beforeAccuracy)} />
            <Metric
              label="Acurácia (depois)"
              value={formatPct(afterAccuracy)}
              highlight={afterAccuracy !== null && beforeAccuracy !== null && afterAccuracy > beforeAccuracy}
            />
            <Metric label="Dataset" value={trainMetrics ? `${trainMetrics.datasetSize} docs` : "—"} />
            <Metric label="Train steps" value={trainMetrics ? String(trainMetrics.trainSteps) : "—"} />
            <Metric label="Loss final" value={trainMetrics ? trainMetrics.loss.toFixed(3) : "—"} />
            <Metric label="Eval accuracy" value={formatPct(trainMetrics?.evalAccuracy ?? null)} />
          </div>

          {beforeAccuracy !== null && afterAccuracy !== null && afterAccuracy > beforeAccuracy && (
            <p className="rounded-md bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
              Fine-tune simulado melhorou a acurácia em{" "}
              <strong>{((afterAccuracy - beforeAccuracy) * 100).toFixed(1)} pp</strong> no
              conjunto toy offline.
            </p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

function Metric({
  label,
  value,
  highlight,
}: {
  label: string;
  value: string;
  highlight?: boolean;
}) {
  return (
    <div className="rounded-md border p-3">
      <p className="text-xs text-[var(--color-muted-foreground)]">{label}</p>
      <p className={`text-lg font-semibold ${highlight ? "text-emerald-700" : ""}`}>{value}</p>
    </div>
  );
}

function formatPct(value: number | null): string {
  if (value === null) return "—";
  return `${(value * 100).toFixed(1)}%`;
}
