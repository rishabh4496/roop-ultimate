module.exports = {
  daemon: true,
  run: [{
    when: "{{exists('react-ui-v3/dist/index.html') && exists('desktop-tauri/src-tauri/target/release/roop-ultimate-desktop.exe')}}",
    method: "shell.run",
    params: {
      path: "desktop-tauri/src-tauri/target/release",
      message: ["roop-ultimate-desktop.exe"]
    }
  }]
}
