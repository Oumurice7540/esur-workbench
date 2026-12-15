# ESUR Workbench

Windows 原生桌面工作台。Rust 與 GPUI 管理資料表、模型封裝、流程畫布及操作狀態。Python 常駐程序透過 JSON IPC 提供資料處理、訓練和推論。

## 新成員與 AI Agent

先讀 [AGENTS.md](AGENTS.md)，按任務找到原始碼。私人庫需要已授權的 GitHub 連線或本機工作副本。

[架構圖](docs/architecture.md) · [安裝與協作](docs/development.md) · [IPC 請求範例](docs/api-contracts.md) · [回歸測試](docs/testing.md) · [待辦與交接](docs/roadmap.md)

## 開發環境

使用 Windows x64、Python 3.13、Rust stable（Edition 2024）。準備對應的 Windows 編譯工具鏈、Windows SDK 與 fxc.exe。專案中未附編譯器。若 GPUI 找不到 fxc，請將 GPUI_FXC_PATH 指向該檔案。首次安裝需要網路，建議將工作目錄放在短路徑。

```powershell
git clone https://github.com/Oumurice7540/esur-workbench.git
Set-Location esur-workbench
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests\smoke.py --demo
cargo check --manifest-path desktop-gpui/Cargo.toml --workspace --tests --locked
.\Start-ESUR-GPUI.cmd
```

啟動器預設使用 .venv 與 %LOCALAPPDATA%\ESURWorkbench\team-gpui-workspace，可透過 ESUR_WORKBENCH_PYTHON 及 ESUR_GPUI_WORKSPACE 指定其他環境。請使用新的測試工作區。Python 依賴依開發機列出，尚未在全新電腦上完成整套安裝驗證。特殊模型需要另備授權資源與相符的推論套件，例如 torch、tabpfn、causilo。一般開發可使用人工範例。

## 程式入口

| 路徑 | 用途 |
|---|---|
| [desktop-gpui/crates](desktop-gpui/crates) | 12 個 Rust 套件。從 esur-app/src/main.rs 開始 |
| [Worker](desktop-gpui/python/esur_gpui_worker.py) | 通訊協定 1.0、請求分派與模型生命週期 |
| [backend](backend/backend.py) | Workbench 服務與本機文件檢索 |
| [esur_desktop](esur_desktop) | 模型轉接、推論、訓練和分析 |
| [python-trainer/src](python-trainer/src) | 訓練與資料處理的相依模組 |
| [examples](examples) | 人工測試表格及三個合成模型封裝 |
| [resources/reference](resources/reference) | 公開 ICD-10-CM 參照，內容雜湊見 esur_desktop/contract.py |

首次呼叫後端會將缺少的參照檔複製到本機 ESURWorkbench 的 reference 目錄。舊版環境變數名稱仍保留以相容既有服務。此版本不需安裝 Electron、Node.js 或 Qt。

## 驗證

```powershell
$env:ESUR_WORKBENCH_ROOT = (Get-Location).Path
$env:ESUR_WORKBENCH_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
cargo test --manifest-path desktop-gpui/Cargo.toml --locked -p esur-core -p esur-data -p esur-model -p esur-runtime -p esur-training
cargo test --manifest-path desktop-gpui/Cargo.toml --locked -p esur-runtime --test e2e_backend_contracts -- --ignored --exact e2e_codex_2001_batch_regression_and_csv_export
```

人工單筆測試應得到兩筆正類及一筆負類，門檻為 0.55。批次案例核對 2,001 列的統計及 CSV 匯出。完整桌面操作、外部模型相容性及 GPU 效能需另行驗收。

## 團隊文件

- [Rust 與 Python 分工](docs/04_Rust%20模組與%20Python%20分工.pdf)
- [系統設計規格書](docs/ESUR_Workbench_SDD_通用型機器學習工作台.pdf)
- [團隊重構手冊](docs/團隊重構手冊_合訂本.pdf)
- [其他分冊](docs) 與 [協作規範](CONTRIBUTING.md)

PDF 記錄拆分前的架構及重構提案。文件內提到的 desktop-electron/backend.py 已在此版本移至 backend/backend.py。舊版雙入口比較僅供遷移參考。驗收案例為測試規格，實際通過範圍以執行紀錄為準。
