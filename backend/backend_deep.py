"""Deep Assistant, workspace operations, and connected model handlers."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
from pathlib import Path

import model_connection
from esur_desktop import autonomous_training, iai
from file_preview import LocalPreview
from school_agent import (
    describe_image,
    desktop_action_for,
    desktop_tool_specs,
    school_models,
    school_request,
    search_knowledge,
    validate_text_payload,
)


class DeepMixin:
    def _ensure_deep_session(self):
        if self._deep_session is None:
            try:
                from esur_desktop import deep_assistant
            except ModuleNotFoundError as exc:
                if exc.name != "deepagents":
                    raise
                raise ValueError(
                    "Deep Agents 需要 Python 3.11 以上及桌面 Python 依賴。請依 README.md 安裝。"
                ) from None
            from esur_desktop.deep_research import ResearchWorkspace

            self._deep_session = deep_assistant.DeepAssistantSession(
                self._deep_store,
                research=ResearchWorkspace(
                    lambda: self.report_catalog({}), lambda: self.explore_info({}),
                ),
                desktop_specs=desktop_tool_specs(),
                validate_desktop=self._deep_desktop_action,
                desktop_local=self._deep_desktop_local,
                on_progress=lambda stage, detail: self._emit_event({
                    "event": "deep_progress",
                    "stage": stage,
                    "detail": detail,
                }),
            )
        return self._deep_session

    def _deep_desktop_action(self, name, args):
        action = desktop_action_for(name, args)
        if name == "control_generic_training":
            run_id = action["run_id"] or next(iter(self._deep_linked_runs), "")
            if run_id not in self._deep_linked_runs:
                raise ValueError("這項訓練未連結到目前對話。")
            return {**action, "run_id": run_id}
        return action

    def _deep_desktop_local(self, action):
        name = action["name"]
        if name == "find_workspace_files":
            rows = self._operations.search(action.get("query", ""), action.get("format", ""))
            return {"ok": True, "files": [{"file_ref": row["file_ref"], "format": row["format"]} for row in rows],
                    "local_reply": "\n".join(f"- {row['file_ref']} · `{row['name'].replace(chr(96), '')}`" for row in rows)
                    if rows else "已授權的工作區檔案中沒有符合項目。"}
        if name == "list_workspace_skills":
            return {"ok": True, "skills": [{"skill_id": row["id"], "steps": row["steps"]} for row in self._operations.skills()]}
        if name == "run_workspace_skill":
            return self._operations.run_skill(action["skill_id"], action.get("dataset_ref", ""))
        if name == "review_training_run":
            run_id = action.get("run_id") or next(iter(self._deep_linked_runs), "")
            if not run_id:
                raise ValueError("此對話尚未連結自主訓練，請指定要審查的任務代號。")
            result = self.autonomous_review({"id": run_id,
                                             "left": action.get("left", ""), "right": action.get("right", "")})
            return {"ok": True, "experiment_review": {key: result[key] for key in (
                "run_id", "winner", "split_verified", "candidates_verified", "deltas", "paired",
            )}}
        if name == "get_state":
            state = self.agent_state(self._deep_page)
            summary = {key: state[key] for key in ("page", "rows", "position", "missing", "invalid", "filled") if key in state}
            summary["prediction_ready"] = "prediction" in state
            return {"ok": True, "desktop_state": summary}
        if name == "get_training_result":
            return {"ok": True, "training_state": self._deep_training}
        if name == "prepare_generic_training":
            return {"ok": True, "autonomous_draft": self._prepare_generic_training(action)}
        if name == "read_generic_training":
            run_id = action["run_id"] or next(iter(self._deep_linked_runs), "")
            if not run_id:
                return {"ok": False, "error_code": "NO_CONVERSATION_TRAINING",
                        "local_reply": "此對話尚未連結自主訓練。可以啟動新任務，或提供一個明確的任務代號查詢。"}
            autonomous_training.job_folder(self._autonomous_root, run_id)
            status = next((row for row in autonomous_training.goal_records(self._autonomous_root) if row["id"] == run_id), None)
            if status is None:
                raise ValueError("找不到此任務的訓練狀態。")
            fields = ("id", "phase", "stage", "elapsed", "fits", "requests", "budget", "candidates", "pending",
                      "winner", "holdout", "holdout_reused", "pause_requested", "resumable", "goal", "goal_status",
                      "stop_code")
            return {"ok": True, "autonomous_status": {key: status[key] for key in fields if key in status}}
        if name == "export_generic_training_pdf":
            run_id = action["run_id"] or next(iter(self._deep_linked_runs), "")
            if not run_id:
                raise ValueError("此對話尚未連結自主訓練，請指定要匯出的任務代號。")
            folder = autonomous_training.job_folder(self._autonomous_root, run_id)
            if autonomous_training.read_status(folder)["phase"] != "complete":
                raise ValueError("自主訓練完成後才可匯出完整報告。")
            saved = self._deep_store.save_pdf_report(
                (folder / "report.md").read_text(encoding="utf-8"),
                title="自主訓練實驗報告", filename_stem=folder.name,
            )
            return {"ok": True, "artifact_ref": saved.ref, "pages": saved.pages}
        if name == "predict_rows":
            return {"ok": self.dataset is not None, "available_locally": True,
                    "local_reply": self.predict_rows(action["start"], action["end"])}
        if name == "count_binary_records":
            return {"ok": self.dataset is not None, "available_locally": True,
                    "local_reply": self.count_binary_records(action["columns"])}
        if name == "search_knowledge":
            sources = []
            for record in search_knowledge(action["query"]):
                try:
                    validate_text_payload({"messages": [record]}, self.agent_forbidden())
                except ValueError:
                    continue
                sources.append({"id": len(sources) + 1, **record})
            return {"ok": bool(sources), "sources": sources}
        return None

    def workspace_index(self, params):
        return self._operations.index_directory(params["path"])

    def workspace_tools(self, _params):
        return {"files": self._operations.search(limit=256), "skills": self._operations.skills(),
                "datasets": self._deep_store.workspace_context_summary()["datasets"]}

    def workspace_import_skill(self, params):
        return self._operations.import_skill(params["path"])

    def workspace_run_skill(self, params):
        return self._operations.run_skill(params["skill_id"], params["dataset_ref"])

    def workspace_prepare_analysis(self, params):
        return self._operations.prepare_analysis(params["files"], params["code"])

    def workspace_run_analysis(self, params):
        return self._operations.run_analysis(params["id"])

    def workspace_cancel_analysis(self, params):
        self._operations.analysis_drafts.pop(params["id"], None)
        return None

    def workspace_analysis_folder(self, params):
        return str(self._operations.analysis_folder(params["id"]))

    def assistant_start(self, params):
        return self.agent.start(params["text"], self.agent_state("predict"), self.agent_forbidden(), params.get("model", iai.MODEL))

    def assistant_models(self, _params):
        return school_models()

    def connected_model_chat(self, params):
        text = params.get("text")
        if params.get("probe") is True:
            text = "這是一則連線測試。請只回覆：連線成功。"
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            raise ValueError("請輸入有效的文字訊息。")
        profile = params["profile"]
        if profile["provider"] == "cloud":
            from esur_desktop.deep_assistant import _validate_user_text
            _validate_user_text(text)
            validate_text_payload({"messages": [{"role": "user", "content": text}]}, self.agent_forbidden())
            if self._deep_store.mentions_identifier(text):
                raise ValueError("訊息含工作區資料識別值，未送出。")
        return model_connection.chat(profile, text.strip())

    def assistant_training_analysis(self, params):
        return self.agent.analyze_training(
            "依現有訓練結果，下一步最值得驗證什麼？",
            params.get("training_iteration"), self.agent_forbidden(), params["model"],
        )

    def assistant_image(self, params):
        return describe_image(params["text"], params["model"], params["image"], self.agent_forbidden())

    def assistant_next(self, params):
        if self.agent.pending and self.agent.pending[0]["name"] == "get_training_result":
            state = {"training_iteration": params.get("training_iteration")}
        else:
            state = self.agent_state(params["page"])
        return self.agent.advance(params, state, self.agent_forbidden())

    def deep_stage_file(self, params):
        path = Path(params["path"])
        import_now = bool(params.get("importNow", False))
        if import_now and path.suffix.lower() in (".csv", ".xlsx"):
            ds = self._deep_store.import_dataset_by_path(path)
            return {"fileRef": ds.ref, "datasetRef": ds.ref, "workspace": self._deep_store.workspace_context_summary()}
        ref = self._deep_store.stage_local_file(path)
        return {"fileRef": ref, "workspace": self._deep_store.workspace_context_summary()}

    def deep_workspace(self, _params):
        try:
            ver = importlib_metadata.version("deepagents")
        except importlib_metadata.PackageNotFoundError:
            ver = "uninstalled"
        return {
            "workspace": self._deep_store.workspace_context_summary(),
            "sdkVersion": ver,
        }

    def deep_send(self, params):
        with self._deep_lock:
            chat = params.get("chat")
            if self._deep_conversation != chat:
                self._deep_session = None
                self._deep_conversation = chat
            session = self._ensure_deep_session()
            text = str(params.get("text") or "")
            model = str(params.get("model") or iai.MODEL)
            file_ref = str(params.get("fileRef") or "")
            self._deep_desktop_context(params)
            session.research.status(params.get("exploration"))
            for token in self.agent_forbidden():
                session.add_forbidden_token(token)
            return session.send(
                text, model=model, attached_file_ref=file_ref, history=params.get("history"),
                has_linked_training=bool(self._deep_linked_runs),
            )

    def deep_cancel(self, _params):
        session = self._deep_session
        if session is not None:
            session.cancel()
        return {"cancelled": True}

    def _deep_desktop_context(self, params):
        if params.get("page") in ("predict", "train", "models"):
            self._deep_page = params["page"]
        self._deep_training = params.get("training") or {}
        self._deep_linked_runs = tuple(params.get("linkedRuns") or ())

    def deep_resume(self, params):
        with self._deep_lock:
            if self._deep_session is None or self._deep_conversation != params.get("chat"):
                raise ValueError("目前沒有等待中的桌面操作。")
            self._deep_desktop_context(params)
            self._deep_session.research.status(params.get("exploration"))
            for token in self.agent_forbidden():
                self._deep_session.add_forbidden_token(token)
            return self._deep_session.resume_desktop(
                params.get("actionId"), ok=params.get("ok"), cancelled=params.get("cancelled"),
            )

    def deep_table_path(self, params):
        ref = params["ref"]
        dataset = self._deep_store.datasets.get(ref)
        path = dataset.path if dataset else self._deep_store.staged_files.get(ref)
        if path is None:
            raise ValueError("找不到這個本機檔案代號。")
        return str(path)

    def deep_explore_draft(self, params):
        ref = str(params.get("ref") or "")
        draft = self._deep_session.research.drafts.get(ref) if self._deep_session else None
        if draft is None:
            raise ValueError("找不到這份探索草案，請重新建立。")
        return draft

    def deep_open_artifact(self, params):
        ref = str(params.get("ref") or "").strip()
        art = self._deep_store.artifacts.get(ref)
        if art is None or not art.pdf_path.is_file():
            raise ValueError(f"找不到已匯出的 PDF 產物：{ref}")
        preview = LocalPreview.open(art.pdf_path)
        opened = self.set_preview(preview, None)
        return {
            **opened,
            "artifact": {
                "ref": art.ref,
                "title": art.title,
                "filename": art.filename,
                "pages": art.pages,
                "sizeBytes": art.size_bytes,
                "checkRef": art.check_ref,
                "datasetRef": art.dataset_ref,
            },
        }

    def deep_artifact_path(self, params):
        ref = str(params.get("ref") or "").strip()
        art = self._deep_store.artifacts.get(ref)
        if art is None or not art.pdf_path.is_file():
            raise ValueError(f"找不到已匯出的 PDF 產物：{ref}")
        return {"pdfPath": str(art.pdf_path), "filename": art.filename}

    def deep_retry_export(self, params):
        check_ref = str(params.get("checkRef") or "").strip()
        res = self._deep_store.tool_export_check_report_pdf(check_ref=check_ref)
        art = self._deep_store.artifacts[res["artifact_ref"]]
        return {
            "artifact": {
                "ref": art.ref,
                "kind": art.kind,
                "title": art.title,
                "filename": art.filename,
                "pages": art.pages,
                "sizeBytes": art.size_bytes,
                "checkRef": art.check_ref,
                "datasetRef": art.dataset_ref,
            },
            "workspace": self._deep_store.workspace_context_summary(),
        }

    def school_explanation(self, _params):
        analysis = self.last_analysis
        if analysis is None:
            raise ValueError("請先執行目前資料列的預測。")
        raw = school_request(iai.request_body(analysis, model=iai.MODEL, limited=True))
        try:
            answer = iai.parse_response(raw, analysis)
        except ValueError:
            raise ValueError("校內 AI 解釋回覆格式不符。") from None
        return {"text": answer.text}
