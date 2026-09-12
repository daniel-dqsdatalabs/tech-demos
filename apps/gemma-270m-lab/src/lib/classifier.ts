import dataset from "@/data/pt-br-docs.json";
import { normalizeText, tokenize } from "@/lib/utils";

export type LabelId = (typeof dataset.labels)[number]["id"];

export interface LabelDefinition {
  id: LabelId;
  name: string;
  keywords: string[];
}

export interface LoraConfig {
  rank: number;
  epochs: number;
  learningRate: number;
  batchSize: number;
}

export interface ClassificationResult {
  labelId: LabelId;
  labelName: string;
  confidence: number;
  scores: Record<LabelId, number>;
}

export interface TrainMetrics {
  datasetSize: number;
  trainSteps: number;
  evalAccuracy: number;
  loss: number;
}

export interface FineTuneState {
  isTuned: boolean;
  metrics: TrainMetrics | null;
  beforeAccuracy: number;
  afterAccuracy: number;
}

const LABELS = dataset.labels as LabelDefinition[];
const SAMPLES = dataset.samples;

function buildIdf(corpus: string[]): Map<string, number> {
  const docFreq = new Map<string, number>();
  for (const doc of corpus) {
    const tokens = new Set(tokenize(doc));
    for (const token of tokens) {
      docFreq.set(token, (docFreq.get(token) ?? 0) + 1);
    }
  }
  const n = corpus.length;
  const idf = new Map<string, number>();
  for (const [token, df] of docFreq) {
    idf.set(token, Math.log((n + 1) / (df + 1)) + 1);
  }
  return idf;
}

function keywordBoost(text: string, keywords: string[]): number {
  const normalized = normalizeText(text);
  let hits = 0;
  for (const kw of keywords) {
    if (normalized.includes(normalizeText(kw))) {
      hits += 1;
    }
  }
  return hits / keywords.length;
}

export class DemoGemmaClassifier {
  private weights: Map<LabelId, Map<string, number>>;
  private idf: Map<string, number>;
  private tunedMultiplier = 1;
  private isTuned = false;

  constructor() {
    const corpus = SAMPLES.map((s) => s.text);
    this.idf = buildIdf(corpus);
    this.weights = new Map();
    for (const label of LABELS) {
      this.weights.set(label.id, new Map());
    }
  }

  getLabels(): LabelDefinition[] {
    return LABELS;
  }

  getSamples() {
    return SAMPLES;
  }

  classify(text: string): ClassificationResult {
    const tokens = tokenize(text);
    const scores: Record<string, number> = {};

    for (const label of LABELS) {
      const labelWeights = this.weights.get(label.id)!;
      let tfidfScore = 0;
      for (const token of tokens) {
        const idf = this.idf.get(token) ?? 0.5;
        const w = this.isTuned ? (labelWeights.get(token) ?? 0) : 0;
        tfidfScore += (1 + w) * idf;
      }
      const kwScore = keywordBoost(text, label.keywords);
      const kwWeight = this.isTuned ? 35 * this.tunedMultiplier : 10;
      const combined = tfidfScore * (this.isTuned ? 0.8 : 0.2) + kwScore * kwWeight;
      scores[label.id] = combined;
    }

    const sorted = Object.entries(scores).sort((a, b) => b[1] - a[1]);
    const [bestId, bestScore] = sorted[0];
    const total = sorted.reduce((sum, [, s]) => sum + Math.max(s, 0.001), 0);
    const confidence = Math.min(0.99, Math.max(0.35, bestScore / total));

    const label = LABELS.find((l) => l.id === bestId)!;
    return {
      labelId: label.id as LabelId,
      labelName: label.name,
      confidence,
      scores: scores as Record<LabelId, number>,
    };
  }

  evaluateAccuracy(): number {
    let correct = 0;
    for (const sample of SAMPLES) {
      const result = this.classify(sample.text);
      if (result.labelId === sample.label) {
        correct += 1;
      }
    }
    return correct / SAMPLES.length;
  }

  async simulateFineTune(
    config: LoraConfig,
    onProgress?: (step: number, total: number) => void
  ): Promise<TrainMetrics> {
    const totalSteps = config.epochs * Math.ceil(SAMPLES.length / config.batchSize);

    for (let step = 0; step < totalSteps; step++) {
      const sample = SAMPLES[step % SAMPLES.length];
      const tokens = tokenize(sample.text);
      const labelWeights = this.weights.get(sample.label as LabelId)!;

      for (const token of tokens) {
        const current = labelWeights.get(token) ?? 0;
        const boost = config.learningRate * (1 + config.rank / 16);
        labelWeights.set(token, current + boost);
      }

      if (onProgress && step % 2 === 0) {
        onProgress(step + 1, totalSteps);
        await new Promise((r) => setTimeout(r, 8));
      }
    }

    this.isTuned = true;
    this.tunedMultiplier = 1 + config.rank / 32 + config.epochs * 0.05;
    const afterAccuracy = this.evaluateAccuracy();

    return {
      datasetSize: SAMPLES.length,
      trainSteps: totalSteps,
      evalAccuracy: afterAccuracy,
      loss: Math.max(0.05, 1.2 - afterAccuracy),
    };
  }

  reset() {
    for (const label of LABELS) {
      this.weights.set(label.id, new Map());
    }
    this.tunedMultiplier = 1;
    this.isTuned = false;
  }
}

export const defaultLoraConfig: LoraConfig = {
  rank: 8,
  epochs: 3,
  learningRate: 0.05,
  batchSize: 4,
};
