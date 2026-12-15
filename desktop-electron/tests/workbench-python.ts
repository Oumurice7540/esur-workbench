import path from "node:path";
import os from "node:os";

// Use the same isolated runtime as the Electron Python bridge for synthetic fixtures.
export const workbenchPython = process.env.ESUR_WORKBENCH_PYTHON ?? path.join(
  process.env.LOCALAPPDATA ?? os.homedir(), "ESURWorkbench", "python-runtime",
  process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
);
