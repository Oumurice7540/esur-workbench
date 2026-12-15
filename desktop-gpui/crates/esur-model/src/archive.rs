//! `.esurmodel` preflight inspection and manifest parsing — strictly read-only,
//! never executes external scripts or model code during preview.

pub use crate::zip_safe::ArchiveSecurityError;
use crate::zip_safe::{VerifiedArchiveContent, verify_esurmodel_bytes};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchivePreflightReport {
    pub filename: String,
    pub archive_bytes: u64,
    pub unpacked_bytes: u64,
    pub file_count: usize,
    pub archive_sha256: String,
    pub bundle_format: String,
    pub interface_version: String,
    pub model_id: String,
    pub name: String,
    pub version: String,
    pub engine: String,
    pub model_type: String,
    pub target_name: String,
    pub feature_count: usize,
    pub thresholds: BTreeMap<String, f64>,
    pub fusion_weights: BTreeMap<String, f64>,
    pub runtime_id: String,
    pub gpu_required: bool,
    pub context_required: bool,
    pub python_packages: Vec<String>,
    pub has_inference_structure: bool,
    pub inference_structure_kind: Option<String>,
    pub weight_fingerprints: Vec<String>,
    pub security_verified: bool,
    pub warnings: Vec<String>,
}

fn read_entry_json(content: &VerifiedArchiveContent, rel: &str) -> Option<serde_json::Value> {
    let bytes = content.entries.get(rel)?.small_json_bytes.as_ref()?;
    serde_json::from_slice(bytes).ok()
}

pub fn inspect_esurmodel_archive(
    path: &Path,
) -> Result<ArchivePreflightReport, ArchiveSecurityError> {
    let raw = fs::read(path)
        .map_err(|e| ArchiveSecurityError::InvalidZip(format!("無法讀取檔案: {e}")))?;
    let filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.esurmodel")
        .to_owned();
    inspect_esurmodel_bytes(&filename, &raw, None)
}

pub fn inspect_esurmodel_bytes(
    filename: &str,
    raw: &[u8],
    max_unpacked_override: Option<u64>,
) -> Result<ArchivePreflightReport, ArchiveSecurityError> {
    let content = verify_esurmodel_bytes(raw, max_unpacked_override)?;

    let mut weight_fingerprints: Vec<String> = content
        .entries
        .values()
        .filter(|e| {
            e.name.ends_with(".cbm")
                || e.name.ends_with(".safetensors")
                || e.name.ends_with(".ubj")
                || e.name.ends_with(".txt")
        })
        .map(|e| format!("{}:{}", e.name, &e.sha256_hex[..16]))
        .collect();
    weight_fingerprints.sort();

    let mut warnings = Vec::new();
    let mut thresholds = BTreeMap::new();
    let mut fusion_weights = BTreeMap::new();

    if let Some(manifest) = read_entry_json(&content, "model_manifest.json")
        .or_else(|| read_entry_json(&content, "bundle/model_manifest.json"))
    {
        let interface_version = manifest
            .get("interface_version")
            .and_then(|v| v.as_str())
            .unwrap_or("1.0")
            .to_owned();
        if interface_version != "1.0" {
            return Err(ArchiveSecurityError::InvalidIndex(format!(
                "不支援的模型介面版本: {interface_version}"
            )));
        }
        let model_id = manifest
            .get("model_id")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let name = manifest
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or(&model_id)
            .to_owned();
        let version = manifest
            .get("version")
            .and_then(|v| v.as_str())
            .unwrap_or("1.0")
            .to_owned();
        let engine = manifest
            .get("engine")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let model_type = manifest
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("single")
            .to_owned();
        let target_name = manifest
            .get("target")
            .and_then(|t| t.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();

        // Parse input_schema (inline or relative JSON path)
        let input_schema = match manifest.get("input_schema") {
            Some(serde_json::Value::String(rel)) => read_entry_json(&content, rel),
            Some(obj @ serde_json::Value::Object(_)) => Some(obj.clone()),
            _ => None,
        };
        let feature_count = input_schema
            .as_ref()
            .and_then(|s| s.get("fields"))
            .and_then(|f| f.as_array())
            .map(Vec::len)
            .unwrap_or(0);

        // Parse thresholds
        let thresh_val = match manifest.get("thresholds") {
            Some(serde_json::Value::String(rel)) => read_entry_json(&content, rel),
            Some(obj @ serde_json::Value::Object(_)) => Some(obj.clone()),
            _ => None,
        };
        if let Some(obj) = thresh_val.as_ref().and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(num) = v.as_f64()
                    && num.is_finite()
                {
                    thresholds.insert(k.clone(), num);
                }
            }
        }

        // Parse routing / fusion weights (R4)
        let routing_val = match manifest.get("routing") {
            Some(serde_json::Value::String(rel)) => read_entry_json(&content, rel),
            Some(obj @ serde_json::Value::Object(_)) => Some(obj.clone()),
            _ => None,
        };
        if let Some(weights_obj) = routing_val
            .as_ref()
            .and_then(|r| r.get("l2_weights").or_else(|| r.get("weights")))
            .and_then(|w| w.as_object())
        {
            for (k, v) in weights_obj {
                if let Some(num) = v.as_f64() {
                    fusion_weights.insert(k.clone(), num);
                }
            }
        }

        // Parse runtime requirements & reject forbidden external_python
        let runtime_val = match manifest.get("runtime") {
            Some(serde_json::Value::String(rel)) => read_entry_json(&content, rel),
            Some(obj @ serde_json::Value::Object(_)) => Some(obj.clone()),
            _ => None,
        };
        if let Some(rt) = &runtime_val
            && rt.get("external_python").is_some_and(|v| !v.is_null())
        {
            return Err(ArchiveSecurityError::ForbiddenEntryFlag(
                "安全限制：拒絕聲明任意 external_python 的外部套件".into(),
            ));
        }
        let runtime_id = runtime_val
            .as_ref()
            .and_then(|r| r.get("runtime_id"))
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_owned();
        let gpu_required = runtime_val
            .as_ref()
            .and_then(|r| r.get("gpu_required"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let context_required = runtime_val
            .as_ref()
            .and_then(|r| r.get("context_required"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let python_packages = runtime_val
            .as_ref()
            .and_then(|r| r.get("python_packages"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        if context_required {
            warnings.push(
                "此模型需要額外綁定本機推論上下文後方可執行預測，匯入後可先檢視結構圖。".into(),
            );
        }
        if gpu_required {
            warnings.push("此模型標示需要相容 CUDA GPU 執行環境。".into());
        }

        let inference_structure_kind = if engine == "r4_a1_optimized" {
            Some("r4_a1_optimized".into())
        } else if engine == "visual_flow_v1" || manifest.get("flow").is_some() {
            Some("visual_flow_v1".into())
        } else {
            None
        };

        return Ok(ArchivePreflightReport {
            filename: filename.to_owned(),
            archive_bytes: raw.len() as u64,
            unpacked_bytes: content.total_unpacked_bytes,
            file_count: content.entries.len(),
            archive_sha256: content.archive_sha256,
            bundle_format: "unified_v1".into(),
            interface_version,
            model_id,
            name,
            version,
            engine,
            model_type,
            target_name,
            feature_count,
            thresholds,
            fusion_weights,
            runtime_id,
            gpu_required,
            context_required,
            python_packages,
            has_inference_structure: inference_structure_kind.is_some(),
            inference_structure_kind,
            weight_fingerprints,
            security_verified: true,
            warnings,
        });
    }

    if let Some(bundle) = read_entry_json(&content, "bundle.json")
        .or_else(|| read_entry_json(&content, "bundle/bundle.json"))
    {
        let meta = read_entry_json(&content, "meta.json");
        let name = meta
            .as_ref()
            .and_then(|m| m.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or(filename)
            .to_owned();
        if let Some(t) = bundle.get("threshold").and_then(|v| v.as_f64()) {
            thresholds.insert("default".into(), t);
        }
        let feature_count = bundle
            .get("features")
            .and_then(|v| v.as_array())
            .map(Vec::len)
            .unwrap_or(0);
        return Ok(ArchivePreflightReport {
            filename: filename.to_owned(),
            archive_bytes: raw.len() as u64,
            unpacked_bytes: content.total_unpacked_bytes,
            file_count: content.entries.len(),
            archive_sha256: content.archive_sha256,
            bundle_format: "legacy_tabular".into(),
            interface_version: "1.0".into(),
            model_id: name.clone(),
            name,
            version: "legacy".into(),
            engine: "tabular_bundle".into(),
            model_type: "ensemble".into(),
            target_name: bundle
                .get("label")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned(),
            feature_count,
            thresholds,
            fusion_weights,
            runtime_id: "default".into(),
            gpu_required: false,
            context_required: false,
            python_packages: vec![],
            has_inference_structure: false,
            inference_structure_kind: None,
            weight_fingerprints,
            security_verified: true,
            warnings,
        });
    }

    if let Some(k4) = read_entry_json(&content, "manifest.json") {
        let th = read_entry_json(&content, "threshold.json");
        if let Some(t) = th
            .as_ref()
            .and_then(|v| v.get("threshold"))
            .and_then(|v| v.as_f64())
        {
            thresholds.insert("default".into(), t);
        }
        return Ok(ArchivePreflightReport {
            filename: filename.to_owned(),
            archive_bytes: raw.len() as u64,
            unpacked_bytes: content.total_unpacked_bytes,
            file_count: content.entries.len(),
            archive_sha256: content.archive_sha256,
            bundle_format: "legacy_k4".into(),
            interface_version: "1.0".into(),
            model_id: k4
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("k4")
                .to_owned(),
            name: k4
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("CatBoost K4")
                .to_owned(),
            version: k4
                .get("version")
                .and_then(|v| v.as_str())
                .unwrap_or("1.0")
                .to_owned(),
            engine: "k4_catboost".into(),
            model_type: "single".into(),
            target_name: "OPwithin72hr".into(),
            feature_count: 182,
            thresholds,
            fusion_weights,
            runtime_id: "default".into(),
            gpu_required: false,
            context_required: false,
            python_packages: vec!["catboost".into()],
            has_inference_structure: false,
            inference_structure_kind: None,
            weight_fingerprints,
            security_verified: true,
            warnings,
        });
    }

    Err(ArchiveSecurityError::InvalidIndex(
        "找不到 model_manifest.json、bundle.json 或 manifest.json".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::sha256_hex;

    /// Minimal stored-ZIP builder for crafting adversarial security test archives in unit tests.
    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, data) in entries {
            let local_off = out.len() as u32;
            let nb = name.as_bytes();
            let crc = crc32_simple(data);
            // Local header
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes()); // version
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // method = Stored
            out.extend_from_slice(&0u32.to_le_bytes()); // time/date
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(data);
            // Central directory entry
            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_off = out.len() as u32;
        let cd_len = cd.len() as u32;
        out.extend_from_slice(&cd);
        // EOCD
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn crc32_simple(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn sha_hex(b: &[u8]) -> String {
        sha256_hex(b)
    }

    #[test]
    fn inspects_real_synthetic_esurmodel_examples() {
        let examples = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("examples");

        let r4 = inspect_esurmodel_archive(&examples.join("R4-A1-Optimized-Synthetic.esurmodel"))
            .expect("R4 synthetic esurmodel valid");
        assert!(r4.security_verified);
        assert_eq!(r4.bundle_format, "unified_v1");
        assert_eq!(r4.engine, "r4_a1_optimized");
        assert!(r4.has_inference_structure);
        assert_eq!(
            r4.inference_structure_kind.as_deref(),
            Some("r4_a1_optimized")
        );
        assert_eq!(r4.feature_count, 143);
        assert!(!r4.thresholds.is_empty());

        let cal = inspect_esurmodel_archive(&examples.join("R4-Calibration-Demo.esurmodel"))
            .expect("R4 calibration demo valid");
        assert_eq!(cal.engine, "r4_a1_optimized");
        assert_eq!(r4.weight_fingerprints, cal.weight_fingerprints);
        assert_ne!(r4.thresholds, cal.thresholds);

        let flow = inspect_esurmodel_archive(&examples.join("Visual-Flow-Synthetic.esurmodel"))
            .expect("Visual flow synthetic valid");
        assert!(flow.security_verified);
        assert_eq!(flow.engine, "visual_flow_v1");
        assert_eq!(
            flow.inference_structure_kind.as_deref(),
            Some("visual_flow_v1")
        );
    }

    #[test]
    fn rejects_path_traversal_script_injection_hash_tamper_and_zip_bomb() {
        // 1. Path traversal
        let z_trav = build_stored_zip(&[("../evil.json", b"{}")]);
        assert!(matches!(
            inspect_esurmodel_bytes("evil.esurmodel", &z_trav, None),
            Err(ArchiveSecurityError::UnsafePath(_))
        ));

        // 2. Forbidden Python script / pickle
        let z_py = build_stored_zip(&[("payload.py", b"import os")]);
        assert!(matches!(
            inspect_esurmodel_bytes("script.esurmodel", &z_py, None),
            Err(ArchiveSecurityError::ForbiddenExtension(_))
        ));

        // 3. Embedded context directory rejected
        let z_ctx = build_stored_zip(&[("context/context_manifest.json", b"{}")]);
        assert!(matches!(
            inspect_esurmodel_bytes("ctx.esurmodel", &z_ctx, None),
            Err(ArchiveSecurityError::UnsafePath(_))
        ));

        // 4. SHA-256 mismatch detected
        let manifest = br#"{"interface_version":"1.0","model_id":"m","name":"M","version":"1","engine":"k4_catboost"}"#;
        let idx = serde_json::json!({
            "format": "esurmodel_v1",
            "sha256": { "model_manifest.json": "0000000000000000000000000000000000000000000000000000000000000000" }
        })
        .to_string();
        let z_tamper = build_stored_zip(&[
            ("esurmodel.json", idx.as_bytes()),
            ("model_manifest.json", manifest),
        ]);
        assert!(matches!(
            inspect_esurmodel_bytes("tamper.esurmodel", &z_tamper, None),
            Err(ArchiveSecurityError::HashMismatch(_))
        ));

        // 5. Unpacked size cap (ZIP bomb protection)
        let big = vec![b'A'; 4096];
        let idx_ok = serde_json::json!({
            "format": "esurmodel_v1",
            "sha256": { "model_manifest.json": sha_hex(&big) }
        })
        .to_string();
        let z_big = build_stored_zip(&[
            ("esurmodel.json", idx_ok.as_bytes()),
            ("model_manifest.json", &big),
        ]);
        assert!(matches!(
            inspect_esurmodel_bytes("bomb.esurmodel", &z_big, Some(1024)),
            Err(ArchiveSecurityError::LimitExceeded(_))
        ));
    }
}
