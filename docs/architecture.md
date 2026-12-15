# 執行架構與模組責任

[返回開發入口](../AGENTS.md) · [Rust 模組分工 PDF](04_Rust%20模組與%20Python%20分工.pdf)

```mermaid
flowchart TD
  A[esur-app / GPUI] --> B[esur-data / esur-model]
  A --> C[esur-runtime]
  C <-->|JSON Lines| D[esur_gpui_worker.py]
  D --> E[backend/backend.py]
  I[Electron / React] --> J[Preload and main process]
  J <--> K[PythonBridge]
  K <-->|JSON Lines| E
  E --> F[esur_desktop / model_runtime]
  E --> G[python-trainer / src]
  A --> H[esur-flow / esur-charts]
```

## 三條常用追查路徑

1. **啟動**　[啟動器](../Start-ESUR-GPUI.cmd) 設定專案根目錄、Python 與工作區。[RuntimePaths](../desktop-gpui/crates/esur-platform/src/paths.rs) 尋找 Worker。若執行到其他版本，先確認實際執行檔和環境變數。
2. **預測**　[esur-app 操作](../desktop-gpui/crates/esur-app/src/actions) 提交請求。[程序管理器](../desktop-gpui/crates/esur-runtime/src/manager.rs) 管理通訊。[Worker](../desktop-gpui/python/esur_gpui_worker.py) 透過 _ensure_workbench 初始化後端。批次另讀快照並保存結果，排查錯列時同時比對快照順序、列 ID 與匯出。
3. **門檻**　[本地統計引擎](../desktop-gpui/crates/esur-charts/src/optimizer.rs) 計算評估指標。[介面操作](../desktop-gpui/crates/esur-app/src/actions/thresholds.rs) 在具有校準 token 且不處於人工模式時，將最佳化交給後端。量測前先確認呼叫路徑。

## 其他模組

[esur-core](../desktop-gpui/crates/esur-core/src) 定義共用型別、資格與任務狀態。[esur-ui](../desktop-gpui/crates/esur-ui/src) 管理元件與主題。[esur-training](../desktop-gpui/crates/esur-training/src) 保存訓練精靈狀態。[esur-assistant](../desktop-gpui/crates/esur-assistant/src) 處理對話及指令。[esur-profiler](../desktop-gpui/crates/esur-profiler/src) 是效能工具入口。

## 舊規格對照

舊文件的 desktop-electron/backend.py 在此庫對應 [backend/backend.py](../backend/backend.py)。保留的 ESUR_ELECTRON_PRIVATE 變數供相容使用。參照檔由 Worker 在初始化時補入本機，來源為 [公開參照目錄](../resources/reference/icd10cm)，雜湊見 [contract.py](../esur_desktop/contract.py)。
