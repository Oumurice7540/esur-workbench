import { app, dialog, Menu, nativeTheme, type BrowserWindow, type MenuItemConstructorOptions } from "electron";
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { DesktopCommand, DesktopMenu } from "../shared/api";

const appearance = { system: "跟隨系統", light: "淺色", dark: "暗色" } as const;
type Theme = keyof typeof appearance;
const preferencePath = () => path.join(app.getPath("userData"), "esur-appearance.txt");

export function darkAppearance() {
  return nativeTheme.themeSource === "system" ? nativeTheme.shouldUseDarkColors : nativeTheme.themeSource === "dark";
}

export function restoreAppearance() {
  if (process.env.ESUR_ELECTRON_TEST === "1") return;
  try {
    const saved = readFileSync(preferencePath(), "utf8").trim();
    if (saved === "system" || saved === "light" || saved === "dark") nativeTheme.themeSource = saved;
  } catch {
    // A first launch follows Windows appearance.
  }
}

export function setAppearance(window: BrowserWindow, theme: Theme) {
  nativeTheme.themeSource = theme;
  window.webContents.send("desktop:appearance", darkAppearance());
  if (process.env.ESUR_ELECTRON_TEST === "1") return;
  try {
    writeFileSync(preferencePath(), theme, "utf8");
  } catch {
    void dialog.showMessageBox(window, { title: "外觀設定", message: "已切換外觀，但無法儲存設定。", buttons: ["確定"] });
  }
}

export function desktopMenu(window: BrowserWindow, name: DesktopMenu, preferences: {
  theme: (theme: Theme) => void;
  zoom: (step: number) => void;
}) {
  const command = (label: string, value: DesktopCommand): MenuItemConstructorOptions => ({
    id: value, label, click: () => window.webContents.send("desktop:command", value),
  });
  const separator: MenuItemConstructorOptions = { type: "separator" };
  const menus: Record<DesktopMenu, MenuItemConstructorOptions[]> = {
    file: [
      { ...command("開啟資料或文件", "open"), accelerator: "CommandOrControl+O" },
      command("載入人工範例", "sample"), separator,
      { label: "關閉視窗", click: () => window.close() },
    ],
    edit: [
      { label: "復原", role: "undo" }, { label: "重做", role: "redo" }, separator,
      { label: "剪下", role: "cut" }, { label: "複製", role: "copy" },
      { label: "貼上", role: "paste" }, { label: "全選", role: "selectAll" },
    ],
    view: [
      command("模型預測", "predict"), command("訓練方案", "train"), command("模型總覽", "models"),
      separator, command("顯示或收合 AI 助理", "assistant"), separator,
      { label: "外觀", submenu: (Object.keys(appearance) as Theme[]).map(theme => ({
        id: theme, label: appearance[theme], type: "radio", checked: nativeTheme.themeSource === theme,
        click: () => preferences.theme(theme),
      })) }, separator,
      { label: "放大", accelerator: "CommandOrControl+Plus", click: () => preferences.zoom(10) },
      { label: "縮小", accelerator: "CommandOrControl+-", click: () => preferences.zoom(-10) },
      { label: "還原縮放", accelerator: "CommandOrControl+0", click: () => preferences.zoom(0) },
    ],
    help: [{ label: "關於 ESUR 工作台", click: () => {
      void dialog.showMessageBox(window, { title: "關於 ESUR", message: "ESUR 桌面工作台", detail: "急診 72 小時內手術預測研究", buttons: ["確定"] });
    } }],
  };
  return Menu.buildFromTemplate(menus[name]);
}
