import { spawn } from "node:child_process";
import { constants, copyFileSync, appendFileSync, existsSync, mkdirSync, renameSync, statSync } from "node:fs";
import path from "node:path";

export const desktopRoot = path.resolve(__dirname, "../..");
export const repo = path.dirname(desktopRoot);
export const cleanWorkspace = true;
export const offlineRelease = existsSync(path.join(process.resourcesPath, "esur-offline.json"));
const workspaceName = offlineRelease ? "offline-workspace" : "team-electron-workspace";
export const privateRoot = process.env.ESUR_ELECTRON_TEST !== "1"
  ? path.join(process.env.LOCALAPPDATA ?? repo, "ESURWorkbench", workspaceName)
  : process.env.ESUR_ELECTRON_PRIVATE ?? path.join(process.env.LOCALAPPDATA ?? repo, "ESURWorkbench", workspaceName);
// Seed only the public reference files used by the shared Python backend.
function seedReferences() {
  if (offlineRelease || !process.env.LOCALAPPDATA) return;
  const source = path.join(repo, "resources", "reference", "icd10cm");
  const target = path.join(process.env.LOCALAPPDATA, "ESURWorkbench", "reference", "icd10cm");
  mkdirSync(target, { recursive: true });
  for (const file of ["2014.zip", "2023.zip", "tabular-2014.zip", "tabular-2023.zip"]) {
    try {
      copyFileSync(path.join(source, file), path.join(target, file), constants.COPYFILE_EXCL);
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== "EEXIST") throw err;
    }
  }
}

export const logsFolder = path.join(privateRoot, "logs");
const pythonPath = [repo, path.join(repo, "backend"), path.join(repo, "python-trainer", "src")].join(path.delimiter);
const workerEnv = { ...process.env, ESUR_WORKBENCH_CLEAN: "1", ESUR_ELECTRON_PRIVATE: privateRoot,
  ESUR_PDF_ELECTRON: "1", PYTHONUTF8: "1", PYTHONPATH: pythonPath,
  ...(offlineRelease ? { ESUR_WORKBENCH_OFFLINE: "1", NKUST_IAI_API_KEY: "" } : {}) };
const pythonOptions = offlineRelease ? ["-B", "-X", "utf8", "-u"] : ["-u"];
const MAX_STDERR_LOG_BYTES = 1024 * 1024;

function appendStderrLog(chunk: Buffer) {
  try {
    mkdirSync(logsFolder, { recursive: true });
    const target = path.join(logsFolder, "python-stderr.log");
    try {
      if (statSync(target).size > MAX_STDERR_LOG_BYTES) {
        renameSync(target, path.join(logsFolder, "python-stderr.log.1"));
      }
    } catch { /* First log or rotation skipped. */ }
    appendFileSync(target, chunk);
  } catch { /* Best-effort local stderr logging. */ }
}

export function pythonExecutable() {
  const python = offlineRelease ? path.join(process.resourcesPath, "python", "python.exe") : process.env.ESUR_WORKBENCH_PYTHON ?? path.join(
    process.env.LOCALAPPDATA ?? repo, "ESURWorkbench", "python-runtime",
    process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
  );
  if (!existsSync(python)) throw new Error("找不到 ESUR Python 環境，請先依專案說明安裝。");
  return python;
}

export function startPython(args: string[], pipeInput = false) {
  const python = pythonExecutable();
  seedReferences();
  const child = spawn(python, [...pythonOptions, ...args], {
    cwd: repo,
    windowsHide: true,
    stdio: [pipeInput ? "pipe" : "ignore", "pipe", "pipe"],
    env: workerEnv,
  });
  child.stderr?.on("data", (chunk: Buffer) => appendStderrLog(chunk));
  return child;
}

export const iterationWorker = path.join(repo, "esur_desktop", "iteration_worker.py");
export const exploreWorker = path.join(repo, "esur_desktop", "explore_worker.py");

export function startIterationWorker() {
  return spawn(pythonExecutable(), [...pythonOptions, iterationWorker, privateRoot], {
    cwd: repo, windowsHide: true, detached: true, stdio: "ignore",
    env: workerEnv,
  });
}

export function startExploreWorker() {
  return spawn(pythonExecutable(), [...pythonOptions, exploreWorker, privateRoot], {
    cwd: repo, windowsHide: true, detached: true, stdio: "ignore",
    env: workerEnv,
  });
}

export function startAutonomousWorker(runId: string) {
  return spawn(pythonExecutable(), [
    ...pythonOptions, "-m", "esur_desktop.autonomous_training", path.join(privateRoot, "esur-autonomous-training"), runId,
  ], {
    cwd: repo, windowsHide: true, detached: true, stdio: "ignore",
    env: workerEnv,
  });
}
