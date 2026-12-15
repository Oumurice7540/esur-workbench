import { useEffect, useState } from "react";
import type { TrainingGoalRecord } from "../shared/api";
import { goalPhase } from "./goal-panel";

export function ConversationTraining({ id, busy, onOpen }: {
  id: string;
  busy: boolean;
  onOpen: (run: string) => void;
}) {
  const [runs, setRuns] = useState<TrainingGoalRecord[]>([]);
  const [problem, setProblem] = useState(false);

  useEffect(() => {
    if (busy) return;
    let disposed = false;
    let timer: number | undefined;
    async function refresh() {
      try {
        const records = await window.esur.conversationTraining(id);
        if (disposed) return;
        setRuns(records);
        setProblem(false);
        if (records.some(run => run.phase === "ready" || run.phase === "running" || run.pause_requested)) {
          timer = window.setTimeout(refresh, 4000);
        }
      } catch {
        if (!disposed) setProblem(true);
      }
    }
    void refresh();
    return () => { disposed = true; window.clearTimeout(timer); };
  }, [id, busy]);

  if (!runs.length && !problem) return null;
  return <details className="conversation-training" open>
    <summary>此對話的訓練</summary>
    {problem && <p role="status">暫時無法讀取訓練狀態。</p>}
    {runs.map(run => <div className="conversation-training-row" key={run.id}>
      <div>
        <strong>{run.project_title || run.id.slice(-8)}</strong>
        <p>{goalPhase(run)} · 候選 {run.candidates.length}／{run.budget.candidates}
          {run.resumable && " · 可續跑"}</p>
      </div>
      <button type="button" title={run.id} onClick={() => onOpen(run.id)}>查看任務</button>
    </div>)}
  </details>;
}
