//! App updates through Tauri's updater: signed AppImages from GitHub, on two
//! channels. Stable follows the releases, edge follows every push to `main`
//! (a rolling pre-release built by .github/workflows/edge.yml). The app only
//! installs an update whose signature matches the public key in
//! tauri.conf.json. After an update the app restarts, and on launch it gives
//! the background service the new daemon (`service::refresh`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, Url};
use tauri_plugin_updater::UpdaterExt;

/// The changelog of this build, for "what's new".
const CHANGELOG: &str = include_str!("../../../../CHANGELOG.md");

const STABLE_MANIFEST: &str = "https://github.com/f0ld/contio/releases/latest/download/latest.json";
const EDGE_MANIFEST: &str = "https://github.com/f0ld/contio/releases/download/edge/latest.json";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    #[default]
    Stable,
    Edge,
}

impl Channel {
    fn manifest(self) -> &'static str {
        match self {
            Channel::Stable => STABLE_MANIFEST,
            Channel::Edge => EDGE_MANIFEST,
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Prefs {
    channel: Channel,
}

fn prefs_path(app: &AppHandle) -> Option<PathBuf> {
    app.path().app_config_dir().ok().map(|d| d.join("updates.json"))
}

fn load_prefs(app: &AppHandle) -> Prefs {
    prefs_path(app)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_prefs(app: &AppHandle, prefs: &Prefs) -> Result<(), String> {
    let path = prefs_path(app).ok_or("no config directory")?;
    std::fs::create_dir_all(path.parent().expect("has a parent")).map_err(|e| e.to_string())?;
    std::fs::write(&path, serde_json::to_string_pretty(prefs).expect("serializable")).map_err(|e| e.to_string())
}

/// The section of `changelog` for `version` without its heading. Edge builds
/// (`0.4.4-edge.17`) show the Unreleased section.
fn changelog_section(changelog: &str, version: &str) -> Option<String> {
    let name = if version.contains("-edge") { "Unreleased" } else { version };
    let heading = format!("## [{name}]");
    let mut lines = changelog.lines().skip_while(|l| !l.starts_with(&heading)).skip(1);
    let body: Vec<&str> = lines.by_ref().take_while(|l| !l.starts_with("## [")).collect();
    let text = body.join("\n").trim().to_owned();
    (!text.is_empty()).then_some(text)
}

/// The app can only replace itself when it runs as an AppImage.
fn can_update() -> bool {
    std::env::var_os("APPIMAGE").is_some()
}

#[derive(Serialize)]
pub struct UpdateStatus {
    current: String,
    channel: Channel,
    /// Running as an AppImage, so updates can be installed.
    can_update: bool,
    /// What this version brought (CHANGELOG.md).
    whats_new: Option<String>,
}

#[derive(Serialize)]
pub struct AvailableUpdate {
    version: String,
    notes: Option<String>,
    date: Option<String>,
}

#[tauri::command]
pub fn update_status(app: AppHandle) -> UpdateStatus {
    let current = app.package_info().version.to_string();
    UpdateStatus {
        whats_new: changelog_section(CHANGELOG, &current),
        current,
        channel: load_prefs(&app).channel,
        can_update: can_update(),
    }
}

#[tauri::command]
pub fn update_set_channel(app: AppHandle, channel: Channel) -> Result<UpdateStatus, String> {
    save_prefs(&app, &Prefs { channel })?;
    Ok(update_status(app))
}

async fn find(app: &AppHandle) -> Result<Option<tauri_plugin_updater::Update>, String> {
    let url = Url::parse(load_prefs(app).channel.manifest()).expect("static URL");
    let updater = app
        .updater_builder()
        .endpoints(vec![url])
        .map_err(|e| e.to_string())?
        .build()
        .map_err(|e| e.to_string())?;
    updater.check().await.map_err(|e| format!("checking for updates: {e}"))
}

/// A newer version on the chosen channel, if any.
#[tauri::command]
pub async fn update_check(app: AppHandle) -> Result<Option<AvailableUpdate>, String> {
    Ok(find(&app).await?.map(|u| AvailableUpdate {
        version: u.version.clone(),
        notes: u.body.clone().filter(|b| !b.trim().is_empty()),
        date: u.date.map(|d| d.date().to_string()),
    }))
}

/// Download, verify and install the update, then restart into it.
#[tauri::command]
pub async fn update_install(app: AppHandle) -> Result<(), String> {
    if !can_update() {
        return Err("updates need the AppImage; this build can't replace itself".into());
    }
    let update = find(&app).await?.ok_or("already up to date")?;
    update
        .download_and_install(|_, _| {}, || {})
        .await
        .map_err(|e| format!("installing {}: {e}", update.version))?;
    app.restart();
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "# Changelog\n\nintro\n\n## [Unreleased]\n\n### Added\n\n- edge thing\n\n## [0.4.3] - 2026-12-17\n\n### Changed\n\n- faster\n\n## [0.4.2] - 2026-12-11\n\n- older\n";

    #[test]
    fn sections() {
        assert_eq!(changelog_section(LOG, "0.4.3").as_deref(), Some("### Changed\n\n- faster"));
        assert_eq!(changelog_section(LOG, "0.4.2").as_deref(), Some("- older"));
        assert_eq!(changelog_section(LOG, "0.4.4-edge.17").as_deref(), Some("### Added\n\n- edge thing"));
        assert_eq!(changelog_section(LOG, "0.1.0"), None);
        assert_eq!(changelog_section("## [Unreleased]\n\n## [0.4.3]\n- x\n", "0.4.4-edge.1"), None, "empty section");
    }

    #[test]
    fn this_builds_changelog_has_released_versions() {
        assert!(changelog_section(CHANGELOG, "0.4.3").is_some());
    }

    #[test]
    fn channel_manifests() {
        assert!(Channel::Stable.manifest().ends_with("/releases/latest/download/latest.json"));
        assert!(Channel::Edge.manifest().ends_with("/releases/download/edge/latest.json"));
        assert_eq!(serde_json::to_string(&Channel::Edge).unwrap(), "\"edge\"");
    }
}
