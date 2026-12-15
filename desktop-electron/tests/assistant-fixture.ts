import type { DeepAssistantReply } from "../shared/api";

export const assistantFixture = {
  model: "Furen-max", engine: "deepagents", sdkVersion: "0.7.44",
  workspace: { active_dataset_ref: null, active_check_ref: null, staged_file_refs: [], datasets: [], checks: [], artifacts: [] },
  toolSteps: [], artifacts: [], needsConfirmation: false, lastErrorCode: "", retainedCheckRef: null,
  explorationDrafts: [], explorationStatus: null, localReplies: [], sources: [],
} satisfies Omit<DeepAssistantReply, "reply">;
