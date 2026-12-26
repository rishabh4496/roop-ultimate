// Lives in scripts/: a Pinokio script's working directory is its own folder,
// so every path below is one level up from where it was at the root.
module.exports = {
  run: [
    {
      method: "shell.run",
      params: {
        path: "../app",
        message: ["python install_state.py begin --stage tensorrt_repair"]
      }
    },
    {
      method: "log",
      params: {
        text: "Installing TensorRT 10.9 into the existing env...\nThis installs the meta package AND the -libs/-bindings subpackages that actually contain the runtime DLLs (nvinfer_10.dll etc.) onnxruntime needs for the TensorRT execution provider.\nVersion 10.9 matches onnxruntime-gpu 1.23 (its TensorRT EP is built against TensorRT 10.9).\nThis may take a few minutes — the libs package is ~1.6 GB."
      }
    },
    {
      method: "shell.run",
      params: {
        path: "../app",
        message: ["python install_state.py stage --stage runtime_verification"]
      }
    },
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "../app",
        message: [
          "python provision_runtime.py --tensorrt-only"
        ],
        on: [{ event: "/\\[FATAL\\]/", break: true }]
      }
    },
    {
      method: "fs.rm",
      params: {
        path: "../app/models/trt_cache"
      }
    },
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "../app",
        message: [
          "python verify_ort.py --manifest-out .runtime-verification.json"
        ],
        on: [{ event: "/\\[FATAL\\]/", break: true }]
      }
    },
    {
      method: "shell.run",
      params: {
        path: "../app",
        message: ["python install_state.py commit --manifest .runtime-verification.json"]
      }
    },
    {
      when: "{{exists('../.pinokio-install-ready.json')}}",
      method: "log",
      params: {
        text: "Done! TensorRT is now installed and cache cleared.\nRestart the app (Stop → Start) and you should see:\n  Using provider [('TensorrtExecutionProvider', ...)] - Device:cuda"
      }
    }
  ]
}
