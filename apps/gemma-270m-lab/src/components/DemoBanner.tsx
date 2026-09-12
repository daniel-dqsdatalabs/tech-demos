import { AlertTriangle } from "lucide-react";
import { Badge } from "@/components/ui/badge";

export function DemoBanner() {
  return (
    <div className="flex items-center gap-3 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-amber-900">
      <AlertTriangle className="h-5 w-5 shrink-0" />
      <div className="flex flex-1 flex-wrap items-center gap-2 text-sm">
        <Badge variant="warning">DEMO MODE</Badge>
        <span>
          Simula fine-tuning de <strong>google/gemma-3-270m</strong> com adaptador
          heurístico TF-IDF + keywords. Não executa treino real de Gemma (requer GPU).
        </span>
      </div>
    </div>
  );
}
