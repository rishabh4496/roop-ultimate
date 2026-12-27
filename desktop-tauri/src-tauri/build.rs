fn main() {
    // Without these the ACL rejects the app's own commands from the /v3/ page.
    let commands = tauri_build::AppManifest::new().commands(&[
        "get_backend_info",
        "reveal_in_explorer",
        "pick_media_files",
        "restart_backend",
    ]);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(commands))
        .expect("failed to run tauri-build");
}
