# ESUR Workbench 開發入口

這是 Windows 桌面機器學習工作台。GPUI 與 Rust 管理畫面、資料及程序，Python 執行模型。另提供 Electron / React 版。先辨識任務指定的介面，修改共用後端時要驗證雙端。請依使用者指定的任務及分支工作。

## 接手前

1. 先確認能讀到 [Cargo 工作區](desktop-gpui/Cargo.toml)、[Worker](desktop-gpui/python/esur_gpui_worker.py) 和 [後端](backend/backend.py)。Electron 任務請讀 [桌面入口](desktop-electron/README.md)。只有網址或摘要時，請明說缺少原始碼。
2. 在本機執行 `git status -sb`、`git rev-parse HEAD`，記下分支、提交與既有變更。線上唯讀環境則記下可取得的版本。若只要求審查，不寫檔或推送。
3. 用下表選擇入口，先讀現有實作和測試。PDF 記錄拆分前的規格，現行後端在 `backend/`。遇到衝突，列出實作與需求的差異。
4. 修改時使用獨立工作分支，保留他人的變更。多個 Agent 不要共用同一個可寫工作目錄。未經明確授權，不直接推送 main、合併或變更儲存庫權限。

## 按任務找原始碼

| 任務 | 入口 | 核對項目 |
|---|---|---|
| Electron 畫面與主程序 | [React](desktop-electron/src/main.tsx)、[主程序](desktop-electron/electron/main.ts)、[介面](desktop-electron/shared/api.ts) | 先建置再執行 Playwright |
| Electron 推論 | [Preload](desktop-electron/electron/preload.ts)、[橋接](desktop-electron/electron/python-bridge.ts) | 使用 id、method、params，與 GPUI 協定不同 |
| GPUI 視窗、雲母、選單 | [chrome.rs](desktop-gpui/crates/esur-app/src/chrome.rs)、[主程式](desktop-gpui/crates/esur-app/src/main.rs) | 深淺色、最大化與還原 |
| 表格、排序、切檔 | [esur-data](desktop-gpui/crates/esur-data/src)、[操作](desktop-gpui/crates/esur-app/src/actions/data.rs) | 編輯後的列號、缺值、快速切換 |
| 單筆、批次、解釋 | [單筆](desktop-gpui/crates/esur-app/src/actions/prediction.rs)、[批次](desktop-gpui/crates/esur-app/src/actions/batch.rs)、[Worker](desktop-gpui/python/esur_gpui_worker.py) | 分數、分類、模型版本、晚到結果 |
| 封裝、模型切換 | [Rust 預檢](desktop-gpui/crates/esur-model/src/archive.rs)、[Python 管理器](esur_desktop/model_runtime/manager.py) | 瀏覽結構不可觸發權重載入 |
| 通訊與取消 | [Rust Runtime](desktop-gpui/crates/esur-runtime/src)、[協定](docs/api-contracts.md) | 版本、請求識別、結束程序 |
| 訓練、流程、校準 | [訓練](backend/backend_manual.py)、[流程](esur_desktop/model_runtime/flow.py)、[校準](esur_desktop/model_runtime/calibration.py) | 分離開發集與正式評估，核對門檻等號 |
| 助理 | [指令解析](desktop-gpui/crates/esur-assistant/src)、[操作](desktop-gpui/crates/esur-app/src/actions/assistant.rs) | 不在提示、日誌或提交中寫入憑證 |

## 開發與交付

- 使用人工資料與隔離工作區。不得提交真實資料、正式模型、私有上下文、存取權杖或本機日誌。不要為取得檔案而要求對方公開私人庫或交出密碼。
- 保留 Adapter 回傳的分類、分數、門檻及路徑。更改資料結構時同步檢查 Rust、Python 與對應測試。不要把預覽列數當成總數。
- 依 [測試指南](docs/testing.md) 執行與修改相關的驗證。缺少 Windows 或模型環境時列明未驗證項目。人工案例不得用來推估正式 GPU 效能。
- 交接時記下基準版本、變更檔案、執行指令、實際結果、風險及下一步。只提交本次工作涉及的檔案。

[架構](docs/architecture.md) · [環境與協作](docs/development.md) · [待辦及交接](docs/roadmap.md) · [協作規範](CONTRIBUTING.md)
