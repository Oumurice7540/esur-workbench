# 桌面通訊契約

## Electron

React 透過 [preload](../desktop-electron/electron/preload.ts) 呼叫主程序。主程序的 [PythonBridge](../desktop-electron/electron/python-bridge.ts) 直接啟動 backend/backend.py，逐行送出 JSON，例如 `{"id":1,"method":"info","params":{}}`。依數字 id 配對 result 或 error。無 id 且帶有 event 的訊息交給事件處理器。請同步核對 [TypeScript 型別](../desktop-electron/shared/api.ts)。

## GPUI 與 Python Worker 通訊

[返回開發入口](../AGENTS.md) · [Rust 型別](../desktop-gpui/crates/esur-runtime/src/protocol.rs) · [Python 分派](../desktop-gpui/python/esur_gpui_worker.py)

版本 1.0。標準輸入與輸出採 JSON Lines，每行一個 JSON 物件。Worker 啟動會先送出 ready，表示通訊可用，模型可能尚未初始化。進度事件可穿插在回應之前。

## 最小請求序列

```jsonl
{"protocolVersion":"1.0","requestId":1,"operation":"health_check","params":{}}
{"protocolVersion":"1.0","requestId":2,"operation":"rpc","params":{"method":"info","params":{}}}
{"protocolVersion":"1.0","requestId":3,"operation":"predict_demo_case","params":{"id":1}}
{"protocolVersion":"1.0","requestId":4,"operation":"shutdown","params":{}}
```

Rust 端 requestId 使用 u64。[Python 冒煙測試](../tests/smoke.py) 直接連線時使用字串 ID，不能據此改動 Rust 型別。info 需包在 rpc 內。可呼叫的方法以 ALLOWED_RPC_METHODS 為準。人工案例 id 只接受整數 1、2、3。

| 回應 | 判讀 |
|---|---|
| 成功 | 依 requestId 配對，讀取 ok、result、workerElapsedMs。人工單筆的分數位於 result.prediction.score |
| 失敗 | 讀取 errorCode 與 error。無法解析 JSON 時 requestId 可為 null |
| 進度 | 批次的 batch_progress 使用 jobId 識別，請勿把進度視為最終結果 |

常見錯誤包括 PROTOCOL_VERSION_MISMATCH、INVALID_PARAMS、UNKNOWN_OPERATION、FORBIDDEN_OPERATION 與 VALIDATION_ERROR。收到錯誤時保留階段與代碼，避免輸出原始資料。

## 批次快照

predict_snapshot_batch 要求非空 csvPath。另讀取 filename、temporary、modelId、jobId、stableRowIds 與 syntheticAuthorized。只將可由任務管理的暫存副本標記為 temporary。預覽上限為 2,000 列，完整匯出經 export_batch_prediction。

**已知缺口**　只有 stableRowIds 為陣列且長度等於資料列數時，Worker 才建立列號映射。長度不符時可能略過映射。修正前應先建立重排及異常長度案例，確認處理策略。

變更協定時，同時核對 [Rust 解析](../desktop-gpui/crates/esur-core/src/ipc.rs) 和 [端到端測試](../desktop-gpui/crates/esur-runtime/tests/e2e_backend_contracts.rs)。
