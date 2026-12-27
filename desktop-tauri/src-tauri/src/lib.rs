mod backend_manager;

use backend_manager::{reveal_path_in_os, BackendInfo, BackendManager};
use serde::Serialize;
use tauri::{DragDropEvent, Emitter, Manager, Url, WindowEvent};
use tauri_plugin_dialog::DialogExt;

const NATIVE_DROP_EVENT: &str = "roop://native-file-drop";

const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"];
const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "m4v", "mov", "mkv", "webm", "avi", "ts", "mts", "m2ts", "mxf", "mpg", "mpeg", "wmv",
    "flv", "3gp", "ogv",
];
const FACESET_EXTENSIONS: &[&str] = &["fsz", "fsz3d"];

#[derive(Clone, Serialize)]
struct NativeDropPayload {
    paths: Vec<String>,
}

fn focus_main_window(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

fn splash_script(title: &str, message: &str, is_error: bool) -> String {
    let title_json = serde_json::to_string(title).unwrap_or_else(|_| "\"Roop Ultimate\"".into());
    let msg_json = serde_json::to_string(message).unwrap_or_else(|_| "\"\"".into());
    let accent = if is_error { "#ff6b5e" } else { "#e8c33c" };
    format!(
        r#"(function() {{
  document.documentElement.style.background = '#0e0e0f';
  document.body.style.cssText = 'margin:0;height:100vh;display:flex;align-items:center;justify-content:center;background:#0e0e0f;color:#ecece8;font-family:system-ui,-apple-system,sans-serif;';
  document.body.innerHTML = '';
  var box = document.createElement('div');
  box.style.cssText = 'max-width:460px;padding:24px 28px;border:1px solid rgba(236,236,232,0.12);border-radius:8px;background:#161617;';
  var h = document.createElement('div');
  h.style.cssText = 'font-size:15px;font-weight:600;margin-bottom:8px;display:flex;align-items:center;gap:8px;';
  var dot = document.createElement('span');
  dot.style.cssText = 'width:8px;height:8px;border-radius:2px;background:{accent};display:inline-block;';
  h.appendChild(dot);
  h.appendChild(document.createTextNode({title_json}));
  var p = document.createElement('p');
  p.style.cssText = 'margin:0;font-size:13px;line-height:1.5;color:#b8b8b2;';
  p.textContent = {msg_json};
  box.appendChild(h);
  box.appendChild(p);
  document.body.appendChild(box);
}})();"#
    )
}

fn navigate_to_backend(app: &tauri::AppHandle, info: &BackendInfo) {
    let target = format!("{}/v3/", info.url.trim_end_matches('/'));
    if let (Some(window), Ok(url)) = (app.get_webview_window("main"), Url::parse(&target)) {
        let _ = window.navigate(url);
    }
}

#[tauri::command]
fn get_backend_info(state: tauri::State<'_, BackendManager>) -> BackendInfo {
    state.current_info()
}

#[tauri::command]
fn reveal_in_explorer(path: String) -> Result<bool, String> {
    reveal_path_in_os(&path)
}

#[tauri::command]
async fn pick_media_files(
    app: tauri::AppHandle,
    multiple: Option<bool>,
    kinds: Option<Vec<String>>,
) -> Result<Vec<String>, String> {
    let allow_multiple = multiple.unwrap_or(true);
    let requested = kinds.unwrap_or_else(|| vec!["image".to_string(), "video".to_string()]);
    let mut exts: Vec<&str> = Vec::new();
    for k in &requested {
        match k.as_str() {
            "image" => exts.extend_from_slice(IMAGE_EXTENSIONS),
            "video" => exts.extend_from_slice(VIDEO_EXTENSIONS),
            "faceset" => exts.extend_from_slice(FACESET_EXTENSIONS),
            _ => {}
        }
    }
    if exts.is_empty() {
        exts.extend_from_slice(IMAGE_EXTENSIONS);
        exts.extend_from_slice(VIDEO_EXTENSIONS);
    }

    let (tx, rx) = std::sync::mpsc::channel();
    let builder = app.dialog().file().add_filter("Media", &exts);
    if allow_multiple {
        builder.pick_files(move |paths| {
            let out = paths
                .unwrap_or_default()
                .into_iter()
                .filter_map(|fp| fp.into_path().ok())
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
            let _ = tx.send(out);
        });
    } else {
        builder.pick_file(move |path| {
            let out = path
                .and_then(|fp| fp.into_path().ok())
                .map(|p| vec![p.to_string_lossy().into_owned()])
                .unwrap_or_default();
            let _ = tx.send(out);
        });
    }

    rx.recv().map_err(|_| "file picker cancelled".to_string())
}

#[tauri::command]
async fn restart_backend(app: tauri::AppHandle) -> Result<BackendInfo, String> {
    let info = tauri::async_runtime::spawn_blocking({
        let handle = app.clone();
        move || {
            let mgr = handle.state::<BackendManager>();
            mgr.restart()
        }
    })
    .await
    .map_err(|e| format!("restart task failed: {e}"))??;
    navigate_to_backend(&app, &info);
    Ok(info)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(BackendManager::new())
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            focus_main_window(app);
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .on_window_event(|window, event| {
            if let WindowEvent::DragDrop(DragDropEvent::Drop { paths, .. }) = event {
                let abs_paths: Vec<String> = paths
                    .iter()
                    .filter(|p| p.is_absolute())
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect();
                if !abs_paths.is_empty() {
                    let _ = window.emit(NATIVE_DROP_EVENT, NativeDropPayload { paths: abs_paths });
                }
            }
        })
        .setup(|app| {
            let handle = app.handle().clone();
            if let Some(window) = handle.get_webview_window("main") {
                let _ = window.eval(splash_script(
                    "Starting Roop Ultimate",
                    "Connecting to the local backend. This window will open automatically once ready.",
                    false,
                ));
            }

            std::thread::spawn(move || {
                let manager = handle.state::<BackendManager>();
                match manager.ensure_started() {
                    Ok(info) => navigate_to_backend(&handle, &info),
                    Err(err) => {
                        if let Some(window) = handle.get_webview_window("main") {
                            let _ = window.eval(splash_script(
                                "Backend failed to start",
                                &err,
                                true,
                            ));
                        }
                    }
                }
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_info,
            reveal_in_explorer,
            pick_media_files,
            restart_backend,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Roop Ultimate desktop");
}
