export const workspaceSections = {
  predict: [
    ["predict", ""],
  ],
  train: [
    ["manual", "手動訓練"],
    ["ai", "AI 自主訓練"],
  ],
  models: [
    ["rank", "指標排行"],
    ["seeds", "跨分折"],
    ["pairs", "配對比較"],
    ["installed", "本機模型"],
    ["flow", "流程編輯器"],
    ["thresholds", "門檻最佳化"],
  ],
} as const;

export type WorkspaceSection = (typeof workspaceSections)[keyof typeof workspaceSections][number][0];
export type TrainingSection = (typeof workspaceSections.train)[number][0];
export type RankingSection = "rank" | "seeds" | "pairs";

export const shortReference = (id: string) => id.split("-").at(-1)?.slice(0, 8) ?? id;

export const trainingNavigation = [
  { entry: "manual", label: "手動訓練", sections: ["manual"] },
  { entry: "ai", label: "AI 自主訓練", sections: ["ai"] },
] as const satisfies readonly { entry: TrainingSection; label: string; sections: readonly TrainingSection[] }[];

export function trainingGroup(section: WorkspaceSection) {
  return trainingNavigation.find(group => group.sections.some(child => child === section));
}

const targets: Partial<Record<string, WorkspaceSection>> = {
  import: "predict", "import-sample-button": "predict", "record-picker": "predict",
  "predict-button": "predict", shap: "predict",
  "inspect-training-button": "manual", "feature-catalog": "manual",
  "stop-training-button": "ai",
  ranking: "rank",
};

export function sectionForTargets(ids: readonly string[]) {
  return ids.map(id => targets[id]).find(section => section !== undefined);
}
