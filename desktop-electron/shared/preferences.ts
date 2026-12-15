export type Theme = "system" | "light" | "dark";
export const paneLimits = { nav: [125, 320], assistant: [220, 600], preview: [230, 1000] } as const;
export type Pane = keyof typeof paneLimits;

export interface TrainingDefaults {
  mode: "local" | "hybrid";
  objective: "f1" | "recall";
  candidates: number;
  minutes: number;
  requests: number;
  maxF1Drop: number;
}

export interface Preferences {
  theme: Theme;
  zoom: number;
  chatFont: number;
  widths: Partial<Record<Pane, number>>;
  textModel: string;
  imageModel: string;
  showPointer: boolean;
  startupConversation: "restore" | "new";
  reportFolder: string;
  training: TrainingDefaults;
}

export const defaultPreferences: Preferences = {
  theme: "system", zoom: 100, chatFont: 15, widths: {},
  textModel: "Furen-max", imageModel: "Furen-omni", showPointer: true,
  startupConversation: "restore", reportFolder: "",
  training: { mode: "local", objective: "f1", candidates: 5, minutes: 30, requests: 4, maxF1Drop: 0.005 },
};

export type PreferenceUpdate = Partial<Omit<Preferences, "reportFolder">>;

export interface SystemDetails {
  version: string;
  python: string;
  pythonPath: string;
  cpuThreads: number;
  gpuAvailable: boolean;
  gpuReason: string;
  workspace: string;
  freeBytes: number | null;
  diagnostics: string | null;
  logs: string | null;
}
