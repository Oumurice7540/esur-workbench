import { randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { defaultPreferences, paneLimits, type Pane, type Preferences } from "../shared/preferences";

function object(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function bounded(value: unknown, minimum: number, maximum: number, fallback: number, fraction = false) {
  return typeof value === "number" && Number.isFinite(value) && value >= minimum && value <= maximum
    && (fraction || Number.isInteger(value)) ? value : fallback;
}

function normalize(raw: unknown, saved = defaultPreferences): Preferences {
  const value = object(raw);
  const training = object(value.training);
  const alias = (v: unknown, fallback: string) => typeof v === "string" && /^[A-Za-z0-9_.-]{1,80}$/.test(v) ? v : fallback;
  const widths: Preferences["widths"] = {};
  for (const key of Object.keys(paneLimits) as Pane[]) {
    const [min, max] = paneLimits[key];
    const width = bounded(object(value.widths)[key], min, max, 0);
    if (width) widths[key] = width;
  }
  return {
    theme: value.theme === "system" || value.theme === "dark" || value.theme === "light" ? value.theme : saved.theme,
    zoom: bounded(value.zoom, 80, 150, saved.zoom),
    chatFont: bounded(value.chatFont, 12, 24, saved.chatFont),
    widths: value.widths === undefined ? saved.widths : widths,
    textModel: alias(value.textModel, saved.textModel),
    imageModel: alias(value.imageModel, saved.imageModel),
    showPointer: typeof value.showPointer === "boolean" ? value.showPointer : saved.showPointer,
    startupConversation: value.startupConversation === "restore" || value.startupConversation === "new" ? value.startupConversation : saved.startupConversation,
    reportFolder: typeof value.reportFolder === "string" && path.isAbsolute(value.reportFolder) ? value.reportFolder : saved.reportFolder,
    training: {
      mode: training.mode === "local" || training.mode === "hybrid" ? training.mode : saved.training.mode,
      objective: training.objective === "f1" || training.objective === "recall" ? training.objective : saved.training.objective,
      candidates: bounded(training.candidates, 3, 20, saved.training.candidates),
      minutes: bounded(training.minutes, 1, 1440, saved.training.minutes),
      requests: bounded(training.requests, 1, 40, saved.training.requests),
      maxF1Drop: bounded(training.maxF1Drop, 0, 1, saved.training.maxF1Drop, true),
    },
  };
}

export class PreferenceStore {
  current: Preferences = defaultPreferences;
  loaded = false;

  constructor(private readonly file?: string) {
    if (!file) return;
    try {
      this.current = normalize(JSON.parse(readFileSync(file, "utf8")));
      this.loaded = true;
    }
    catch { /* First launch or unavailable preferences. */ }
  }

  update(patch: unknown, reportFolder = this.current.reportFolder) {
    const next = { ...normalize(patch, this.current), reportFolder };
    if (this.file) {
      const temporary = `${this.file}.${randomUUID()}.tmp`;
      mkdirSync(path.dirname(this.file), { recursive: true });
      try {
        writeFileSync(temporary, JSON.stringify(next), { flag: "wx" });
        renameSync(temporary, this.file);
      } finally {
        rmSync(temporary, { force: true });
      }
    }
    this.current = next;
    return next;
  }
}
