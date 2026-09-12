import { FileText, Loader2, Play, RotateCcw, Sparkles, Upload } from "lucide-react";
import { useCallback, useMemo, useRef, useState } from "react";
import { DemoBanner } from "@/components/DemoBanner";
import { MetricsPanel } from "@/components/MetricsPanel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import {
  DemoGemmaClassifier,
  defaultLoraConfig,
  type ClassificationResult,
  type LoraConfig,
  type TrainMetrics,
} from "@/lib/classifier";
import { extractTextFromPdf } from "@/lib/pdf-extract";

const classifier = new DemoGemmaClassifier();

export default function App() {
  const [text, setText] = useState("");
  const [loraConfig, setLoraConfig] = useState<LoraConfig>(defaultLoraConfig);
  const [result, setResult] = useState<ClassificationResult | null>(null);
  const [beforeAccuracy, setBeforeAccuracy] = useState<number | null>(null);
  const [afterAccuracy, setAfterAccuracy] = useState<number | null>(null);
  const [trainMetrics, setTrainMetrics] = useState<TrainMetrics | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [trainProgress, setTrainProgress] = useState(0);
  const [isExtracting, setIsExtracting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const labels = useMemo(() => classifier.getLabels(), []);
  const samples = useMemo(() => classifier.getSamples(), []);

  const handleClassify = useCallback(() => {
    if (!text.trim()) return;
    const classification = classifier.classify(text);
    setResult(classification);
    if (beforeAccuracy === null) {
      setBeforeAccuracy(classifier.evaluateAccuracy());
    }
  }, [text, beforeAccuracy]);

  const handleFineTune = useCallback(async () => {
    setIsTraining(true);
    setTrainProgress(0);
    if (beforeAccuracy === null) {
      setBeforeAccuracy(classifier.evaluateAccuracy());
    }

    const metrics = await classifier.simulateFineTune(loraConfig, (step, total) => {
      setTrainProgress(Math.round((step / total) * 100));
    });

    setTrainMetrics(metrics);
    setAfterAccuracy(metrics.evalAccuracy);
    setIsTraining(false);

    if (text.trim()) {
      setResult(classifier.classify(text));
    }
  }, [loraConfig, text, beforeAccuracy]);

  const handleReset = useCallback(() => {
    classifier.reset();
    setBeforeAccuracy(null);
    setAfterAccuracy(null);
    setTrainMetrics(null);
    setResult(null);
    setTrainProgress(0);
  }, []);

  const loadSample = useCallback((sampleText: string) => {
    setText(sampleText);
    setResult(null);
  }, []);

  const handleFileUpload = useCallback(async (file: File) => {
    if (file.type === "application/pdf" || file.name.endsWith(".pdf")) {
      setIsExtracting(true);
      try {
        const extracted = await extractTextFromPdf(file);
        setText(extracted || "Não foi possível extrair texto do PDF.");
      } catch {
        setText("Erro ao extrair texto do PDF.");
      } finally {
        setIsExtracting(false);
      }
      return;
    }

    const content = await file.text();
    setText(content);
  }, []);

  return (
    <div className="min-h-screen">
      <header className="border-b bg-white/80 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4">
          <div>
            <h1 className="text-xl font-bold tracking-tight">Gemma 270M Lab</h1>
            <p className="text-sm text-[var(--color-muted-foreground)]">
              Classificação de documentos pt-BR · google/gemma-3-270m
            </p>
          </div>
          <Badge variant="secondary">LoRA fine-tune demo</Badge>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6">
        <DemoBanner />

        <div className="grid gap-6 lg:grid-cols-3">
          <div className="space-y-6 lg:col-span-2">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <FileText className="h-5 w-5" />
                  Texto do documento
                </CardTitle>
                <CardDescription>
                  Cole texto extraído de PDF ou envie arquivo .txt / .pdf
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <Textarea
                  placeholder="Cole aqui o texto do documento em português brasileiro…"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  className="min-h-[200px] font-mono text-xs leading-relaxed"
                />

                <div className="flex flex-wrap gap-2">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".txt,.pdf,text/plain,application/pdf"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) void handleFileUpload(file);
                    }}
                  />
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={isExtracting}
                  >
                    {isExtracting ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Upload className="h-4 w-4" />
                    )}
                    Upload .txt / .pdf
                  </Button>
                  <Button variant="secondary" size="sm" onClick={handleClassify} disabled={!text.trim()}>
                    <Play className="h-4 w-4" />
                    Classificar
                  </Button>
                </div>

                <div>
                  <p className="mb-2 text-xs font-medium text-[var(--color-muted-foreground)]">
                    Exemplos por rótulo
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {samples.slice(0, 7).map((sample, i) => {
                      const labelName = labels.find((l) => l.id === sample.label)?.name ?? sample.label;
                      return (
                        <Button
                          key={i}
                          variant="ghost"
                          size="sm"
                          className="h-auto py-1 text-xs"
                          onClick={() => loadSample(sample.text)}
                        >
                          {labelName}
                        </Button>
                      );
                    })}
                  </div>
                </div>
              </CardContent>
            </Card>

            <MetricsPanel
              result={result}
              beforeAccuracy={beforeAccuracy}
              afterAccuracy={afterAccuracy}
              trainMetrics={trainMetrics}
              isTraining={isTraining}
              trainProgress={trainProgress}
            />
          </div>

          <div className="space-y-6">
            <Card>
              <CardHeader>
                <CardTitle>Rótulos</CardTitle>
                <CardDescription>Classes de documentos pt-BR</CardDescription>
              </CardHeader>
              <CardContent>
                <ul className="space-y-2">
                  {labels.map((label) => (
                    <li
                      key={label.id}
                      className="flex items-center justify-between rounded-md border px-3 py-2 text-sm"
                    >
                      <span>{label.name}</span>
                      <Badge variant="outline">{label.keywords.length} kw</Badge>
                    </li>
                  ))}
                </ul>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Sparkles className="h-5 w-5" />
                  Config LoRA
                </CardTitle>
                <CardDescription>Parâmetros de fine-tune simulado</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <ConfigField
                  label="Rank"
                  value={loraConfig.rank}
                  min={4}
                  max={64}
                  step={4}
                  onChange={(v) => setLoraConfig((c) => ({ ...c, rank: v }))}
                />
                <ConfigField
                  label="Épocas"
                  value={loraConfig.epochs}
                  min={1}
                  max={10}
                  step={1}
                  onChange={(v) => setLoraConfig((c) => ({ ...c, epochs: v }))}
                />
                <ConfigField
                  label="Learning rate"
                  value={loraConfig.learningRate}
                  min={0.01}
                  max={0.2}
                  step={0.01}
                  onChange={(v) => setLoraConfig((c) => ({ ...c, learningRate: v }))}
                />
                <ConfigField
                  label="Batch size"
                  value={loraConfig.batchSize}
                  min={1}
                  max={16}
                  step={1}
                  onChange={(v) => setLoraConfig((c) => ({ ...c, batchSize: v }))}
                />

                <div className="flex flex-col gap-2 pt-2">
                  <Button onClick={() => void handleFineTune()} disabled={isTraining}>
                    {isTraining ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Sparkles className="h-4 w-4" />
                    )}
                    Simular fine-tune
                  </Button>
                  <Button variant="outline" onClick={handleReset} disabled={isTraining}>
                    <RotateCcw className="h-4 w-4" />
                    Resetar modelo
                  </Button>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      </main>
    </div>
  );
}

function ConfigField({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <Label>{label}</Label>
        <span className="text-xs text-[var(--color-muted-foreground)]">{value}</span>
      </div>
      <Input
        type="number"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}
