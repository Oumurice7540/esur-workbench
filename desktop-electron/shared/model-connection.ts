export type ModelProvider = "school" | "local" | "cloud";

export interface ModelConnection {
  provider: ModelProvider;
  baseURL: string;
  model: string;
  hasKey: boolean;
  cloudAllowed: boolean;
}

export interface ModelConnectionInput {
  provider: ModelProvider;
  baseURL: string;
  model: string;
  apiKey: string;
  clearKey: boolean;
}

export const schoolConnection: ModelConnection = {
  provider: "school", baseURL: "", model: "", hasKey: false, cloudAllowed: true,
};
