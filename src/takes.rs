use crate::audit::AuditReport;
use crate::recipe::Recipe;
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_TAKE_SEQ: AtomicU32 = AtomicU32::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TakeManifest {
    pub take_id: String,
    pub name: String,
    pub engine: String,
    #[serde(default)]
    pub output_kind: String,
    pub style: String,
    pub color_mode: String,
    pub grid: String,
    pub atlas_size: u32,
    pub playback: String,
    pub created_unix: u64,
    pub render_ms: f64,
    pub audit_score: u32,
    pub audit_grade: String,
    pub lineiness_score: f32,
    #[serde(default)]
    pub daylight_visibility_score: f32,
    #[serde(default)]
    pub mass_hierarchy_score: f32,
    #[serde(default)]
    pub negative_space_score: f32,
    pub passed: bool,
    pub dir: String,
    pub flipbook_path: String,
    pub contact_sheet_path: String,
    #[serde(default)]
    pub preview_daylight_path: String,
    #[serde(default)]
    pub preview_board_path: String,
    pub preview_gif_path: String,
    pub preview_slow_gif_path: String,
    pub preview_mp4_path: Option<String>,
    pub roblox_luau_path: String,
    #[serde(default)]
    pub roblox_ability_luau_path: String,
    #[serde(default)]
    pub roblox_editable_preview_path: String,
    #[serde(default)]
    pub roblox_rbxmx_path: String,
    #[serde(default)]
    pub flowmap_path: Option<String>,
    #[serde(default)]
    pub normal_map_path: Option<String>,
    pub audit_json_path: String,
    pub recipe_json_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PruneReport {
    pub kept: usize,
    pub removed: usize,
    pub removed_dirs: Vec<String>,
    pub freed_bytes: u64,
}

pub fn slugify(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "vfx".to_string()
    } else {
        trimmed
    }
}

/// Normalizes a path to clean forward slashes and strips Windows verbatim UNC prefixes (`\\?\` / `//?/`).
pub fn strip_unc_prefix(p: &Path) -> String {
    let raw = std::fs::canonicalize(p)
        .unwrap_or_else(|_| p.to_path_buf())
        .to_string_lossy()
        .replace('\\', "/");
    if let Some(rest) = raw.strip_prefix("//?/UNC/") {
        format!("//{rest}")
    } else if let Some(rest) = raw.strip_prefix("//?/") {
        rest.to_string()
    } else {
        raw
    }
}

/// Resolves the takes root directory: uses explicit `override_root`, else `VFXENGINE_TAKES_DIR` env var, else `"takes"`.
pub fn resolve_takes_root(override_root: Option<&Path>) -> PathBuf {
    if let Some(p) = override_root {
        return p.to_path_buf();
    }
    if let Ok(env_dir) = std::env::var("VFXENGINE_TAKES_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from("takes")
}

pub fn make_take_dir(base_out: Option<&Path>, recipe_name: &str) -> Result<(String, PathBuf)> {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let seq = NEXT_TAKE_SEQ.fetch_add(1, Ordering::Relaxed);
    let slug = slugify(recipe_name);
    let take_id = format!("{slug}_{ms}_{seq}");
    let dir = match base_out {
        Some(p) => p.to_path_buf(),
        None => resolve_takes_root(None).join(&take_id),
    };
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("Failed to create output directory '{}'", dir.display()))?;
    Ok((take_id, dir))
}

pub fn save_metadata(
    dir: &Path,
    take_id: &str,
    recipe: &Recipe,
    audit: &AuditReport,
    render_ms: f64,
    has_mp4: bool,
) -> Result<TakeManifest> {
    let recipe_path = dir.join("recipe.json");
    let audit_path = dir.join("audit.json");
    let manifest_path = dir.join("manifest.json");

    std::fs::write(&recipe_path, serde_json::to_string_pretty(recipe)?)?;
    std::fs::write(&audit_path, serde_json::to_string_pretty(audit)?)?;

    let abs = |p: PathBuf| -> String { strip_unc_prefix(&p) };
    let opt_existing = |fname: &str| -> Option<String> {
        let p = dir.join(fname);
        if p.exists() {
            Some(abs(p))
        } else {
            None
        }
    };
    let rbxmx_p = dir.join("roblox_model.rbxmx");

    let manifest = TakeManifest {
        take_id: take_id.to_string(),
        name: recipe.name.clone(),
        engine: recipe.engine.kind_name().to_string(),
        output_kind: recipe.output_kind.name().to_string(),
        style: recipe.style.name().to_string(),
        color_mode: recipe.color_mode.name().to_string(),
        grid: recipe.grid.label(),
        atlas_size: recipe.atlas_size,
        playback: format!("{:?}", recipe.playback).to_lowercase(),
        created_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        render_ms,
        audit_score: audit.score,
        audit_grade: audit.grade.to_string(),
        lineiness_score: audit.lineiness_score,
        daylight_visibility_score: audit.daylight_visibility_score,
        mass_hierarchy_score: audit.thickness.mass_hierarchy_score,
        negative_space_score: audit.negative_space_score,
        passed: audit.passed,
        dir: abs(dir.to_path_buf()),
        flipbook_path: abs(dir.join("flipbook.png")),
        contact_sheet_path: abs(dir.join("contact_sheet.png")),
        preview_daylight_path: abs(dir.join("preview_daylight.png")),
        preview_board_path: abs(dir.join("preview_board.png")),
        preview_gif_path: abs(dir.join("preview.gif")),
        preview_slow_gif_path: abs(dir.join("preview_slow.gif")),
        preview_mp4_path: if has_mp4 {
            Some(abs(dir.join("preview.mp4")))
        } else {
            None
        },
        roblox_luau_path: abs(dir.join("roblox_emitter.luau")),
        roblox_ability_luau_path: abs(dir.join("roblox_ability.luau")),
        roblox_editable_preview_path: abs(dir.join("roblox_editable_preview.luau")),
        roblox_rbxmx_path: if rbxmx_p.exists() {
            abs(rbxmx_p)
        } else {
            String::new()
        },
        flowmap_path: opt_existing("flowmap.png"),
        normal_map_path: opt_existing("normal_map.png"),
        audit_json_path: abs(audit_path),
        recipe_json_path: abs(recipe_path),
    };

    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    Ok(manifest)
}

fn collect_manifests_recursive(
    base_dir: &Path,
    cur_dir: &Path,
    depth: usize,
    out: &mut Vec<(String, TakeManifest)>,
) {
    if depth > 4 {
        return;
    }
    let entries = match std::fs::read_dir(cur_dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if name.starts_with('.') {
                continue;
            }
        }
        let mp = path.join("manifest.json");
        if mp.is_file() {
            if let Ok(text) = std::fs::read_to_string(&mp) {
                if let Ok(mut m) = serde_json::from_str::<TakeManifest>(&text) {
                    let rel = path
                        .strip_prefix(base_dir)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    // Keep manifest dir clean without UNC prefixes even for legacy V1/V2 manifests
                    if m.dir.starts_with("//?/") || m.dir.starts_with("\\\\?\\") {
                        m.dir = strip_unc_prefix(&path);
                    }
                    out.push((rel, m));
                }
            }
        }
        // Always recurse so parent folders containing nested `round_1`, `round_2` are discovered too
        collect_manifests_recursive(base_dir, &path, depth + 1, out);
    }
}

/// Recursively discovers all takes (including nested `auto_refine` round dirs like `foo_refine/round_1`),
/// returning `(normalized_relative_folder, TakeManifest)` sorted newest-first.
pub fn list_takes_with_folders(base_dir: &Path) -> Vec<(String, TakeManifest)> {
    if !base_dir.exists() {
        return Vec::new();
    }
    let mut out = Vec::new();
    collect_manifests_recursive(base_dir, base_dir, 0, &mut out);
    out.sort_by(|(fa, a), (fb, b)| b.created_unix.cmp(&a.created_unix).then_with(|| fb.cmp(fa)));
    out
}

pub fn list_takes(root: &Path) -> Result<Vec<TakeManifest>> {
    if !root.exists() {
        return Ok(Vec::new());
    }
    Ok(list_takes_with_folders(root)
        .into_iter()
        .map(|(_, m)| m)
        .collect())
}

pub fn load_take(root: &Path, take_id: &str) -> Result<TakeManifest> {
    let direct = root.join(take_id).join("manifest.json");
    if direct.is_file() {
        let text = std::fs::read_to_string(&direct)?;
        return Ok(serde_json::from_str(&text)?);
    }
    for (folder, m) in list_takes_with_folders(root) {
        if m.take_id == take_id || folder == take_id {
            return Ok(m);
        }
    }
    Err(anyhow!(
        "Take '{take_id}' not found under {}",
        root.display()
    ))
}

fn dir_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total = total.saturating_add(dir_size_bytes(&p));
            } else if let Ok(meta) = entry.metadata() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Removes older top-level take directories under `base_dir`, keeping the `keep_latest` newest takes.
pub fn prune_takes(base_dir: &Path, keep_latest: usize) -> Result<PruneReport> {
    if !base_dir.exists() {
        return Ok(PruneReport {
            kept: 0,
            removed: 0,
            removed_dirs: Vec::new(),
            freed_bytes: 0,
        });
    }
    let all = list_takes_with_folders(base_dir);
    // Group by top-level directory under base_dir so nested auto_refine folders prune atomically.
    let mut groups: HashMap<String, u64> = HashMap::new();
    for (folder, m) in all {
        let top = folder.split('/').next().unwrap_or(&folder).to_string();
        let entry = groups.entry(top).or_insert(0);
        if m.created_unix > *entry {
            *entry = m.created_unix;
        }
    }
    let mut ordered: Vec<(String, u64)> = groups.into_iter().collect();
    ordered.sort_by(|(na, ta), (nb, tb)| tb.cmp(ta).then_with(|| nb.cmp(na)));

    let kept = ordered.len().min(keep_latest);
    let mut removed_dirs = Vec::new();
    let mut freed_bytes = 0u64;
    for (top, _) in ordered.into_iter().skip(keep_latest) {
        let target = base_dir.join(&top);
        if target.is_dir() {
            freed_bytes = freed_bytes.saturating_add(dir_size_bytes(&target));
            std::fs::remove_dir_all(&target)
                .with_context(|| format!("Failed to remove '{}'", target.display()))?;
            removed_dirs.push(top);
        }
    }

    Ok(PruneReport {
        kept,
        removed: removed_dirs.len(),
        removed_dirs,
        freed_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::audit_flipbook;
    use crate::recipe::preset_recipe;
    use image::RgbaImage;

    fn temp_root(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "vfxengine_takes_test_{tag}_{}_{}",
            std::process::id(),
            NEXT_TAKE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn sub_second_take_ids_are_unique() {
        let root = temp_root("unique");
        let mut ids = std::collections::HashSet::new();
        for _ in 0..8 {
            let (id, _) = make_take_dir(Some(&root.join("sub")), "slash").unwrap();
            assert!(ids.insert(id), "sub-second take IDs must never collide");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn strip_unc_prefix_removes_windows_verbatim_prefix() {
        let p = Path::new(r"\\?\C:\vfxengine\takes\foo");
        assert_eq!(strip_unc_prefix(p), "C:/vfxengine/takes/foo");
        let p2 = Path::new("//?/C:/vfxengine/takes/bar");
        assert_eq!(strip_unc_prefix(p2), "C:/vfxengine/takes/bar");
        let unc = Path::new(r"\\?\UNC\server\share\dir");
        assert_eq!(strip_unc_prefix(unc), "//server/share/dir");
    }

    #[test]
    fn recursive_discovery_and_prune_handle_nested_refine_dirs() {
        let root = temp_root("nested");
        let recipe = preset_recipe("energy_burst").unwrap();
        let img = RgbaImage::from_pixel(64, 64, image::Rgba([255, 180, 60, 255]));
        let audit = audit_flipbook(&img, recipe.grid, recipe.playback);

        let d1 = root.join("take_old");
        let d2 = root.join("refine_run").join("round_1");
        let d3 = root.join("take_new");
        for d in [&d1, &d2, &d3] {
            std::fs::create_dir_all(d).unwrap();
        }
        let mut m1 = save_metadata(&d1, "take_old", &recipe, &audit, 10.0, false).unwrap();
        m1.created_unix = 100;
        std::fs::write(
            d1.join("manifest.json"),
            serde_json::to_string_pretty(&m1).unwrap(),
        )
        .unwrap();

        let mut m2 = save_metadata(&d2, "round_1", &recipe, &audit, 10.0, false).unwrap();
        m2.created_unix = 200;
        std::fs::write(
            d2.join("manifest.json"),
            serde_json::to_string_pretty(&m2).unwrap(),
        )
        .unwrap();

        let mut m3 = save_metadata(&d3, "take_new", &recipe, &audit, 10.0, false).unwrap();
        m3.created_unix = 300;
        std::fs::write(
            d3.join("manifest.json"),
            serde_json::to_string_pretty(&m3).unwrap(),
        )
        .unwrap();

        let listed = list_takes_with_folders(&root);
        assert_eq!(listed.len(), 3);
        let folders: Vec<&str> = listed.iter().map(|(f, _)| f.as_str()).collect();
        assert_eq!(folders, vec!["take_new", "refine_run/round_1", "take_old"]);
        assert!(!listed[0].1.dir.starts_with("//?/"));

        // Keep latest 1 -> keeps take_new, prunes refine_run and take_old
        let report = prune_takes(&root, 1).unwrap();
        assert_eq!(report.kept, 1);
        assert_eq!(report.removed, 2);
        assert!(d3.exists());
        assert!(!d1.exists());
        assert!(!root.join("refine_run").exists());

        let _ = std::fs::remove_dir_all(&root);
    }
}
