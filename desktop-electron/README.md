# Electron 桌面版

[返回首頁](../README.md) · [Agent 索引](../AGENTS.md) · [桌面通訊契約](../docs/api-contracts.md)

本目錄是開發版原始碼。Windows x64 上使用 Node.js 24、npm 11 與 Python 3.13。共用根目錄的 .venv，亦可指定 ESUR_WORKBENCH_PYTHON。從根目錄執行 Start-ESUR-Electron.cmd 可安裝缺少的前端相依、建置並啟動。首次執行 Electron 可能另下載二進位檔。

一般開發工作區位於 %LOCALAPPDATA%\ESURWorkbench\team-electron-workspace，GPUI 另用 team-gpui-workspace。Python 服務啟動前會補入缺少的公開參照檔，不覆蓋既有檔案。測試使用獨立的 ESUR_ELECTRON_PRIVATE。

## 原始碼

- [React 入口](src/main.tsx) 和 [共用型別](shared/api.ts)
- [主程序](electron/main.ts)、[預載腳本](electron/preload.ts) 和 [Python 通訊](electron/python-bridge.ts)
- [環境設定](electron/local-python.ts) 及 [共用服務](../backend/backend.py)

## 開發與驗證

下列 PowerShell 指令從儲存庫根目錄開始。已有 .venv 可略過建立步驟。npm ci 會依鎖檔重建本目錄的 node_modules。

```powershell
py -3.13 -m venv .venv
$env:ESUR_WORKBENCH_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $env:ESUR_WORKBENCH_PYTHON -m pip install -r requirements.txt pytest==9.1.1
Set-Location desktop-electron
npm.cmd ci
npm.cmd run build
npm.cmd test -- tests/shared-backend.spec.ts
npm.cmd test -- tests/performance.spec.ts --grep "synthetic cold"
& $env:ESUR_WORKBENCH_PYTHON -m pytest -q
npm.cmd start
```

第一項桌面測試使用獨立設定檔與三筆人工輸入，分數及分類與 GPUI 基準比對。第二項測試檢查先回傳決策、再取得 SHAP 的一致性。修改 TypeScript 後需重新執行建置。其餘 Playwright 案例可用 npm test -- --list 查看。此版本不含離線安裝包、正式部署工具或私有模型。
