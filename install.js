module.exports = {
  requires: {
    bundle: "ai",
  },
  run: [
    {
      method: "shell.run",
      params: {
        path: "app",
        message: ["python install_state.py begin --stage bootstrap"]
      }
    },
    {
      method: "shell.run",
      params: {
        path: "app",
        message: ["python install_state.py stage --stage python_requirements"]
      }
    },
    // Install Python dependencies for the backend (app/ is already in the repo)
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install -r requirements.txt"
        ]
      }
    },
    {
      method: "shell.run",
      params: {
        path: "app",
        message: ["python install_state.py stage --stage react_build"]
      }
    },
    // Install the React UI's Node dependencies and produce the production
    // build that the backend serves.
    //
    // Node is a BUILD-time dependency only. app/api.py serves the builds
    // itself, so nothing started here needs to keep running afterwards.
    // Building at install time means a failing build is reported during
    // install instead of at first launch. start_react.js builds again on every
    // start so a `git pull` that changes the UI is picked up without a
    // reinstall; that rebuild is ~1s once node_modules is warm.
    {
      method: "shell.run",
      params: {
        env: {
          PATH: [
            "{{path.resolve(cwd, '../../bin/miniforge')}}",
            "{{path.resolve(cwd, '../../bin/miniconda')}}",
            "{{(envs.PATH || envs.Path || '')}}"
          ]
        },
        path: "react-ui-v2",
        message: [
          "npm ci --no-audit --no-fund || node ../react-ui/scripts/verify-build.mjs ci-failed",
          "node ../react-ui/scripts/verify-build.mjs build"
        ],
        on: [{
          event: "/\\[build-verify\\] FAIL/",
          break: true
        }]
      }
    },
    // React UI 3.0 is a separate Vite client served at /v3/. Keep its build
    // independent from V2's source tree while using the same fail-fast check.
    {
      method: "shell.run",
      params: {
        env: {
          PATH: [
            "{{path.resolve(cwd, '../../bin/miniforge')}}",
            "{{path.resolve(cwd, '../../bin/miniconda')}}",
            "{{(envs.PATH || envs.Path || '')}}"
          ]
        },
        path: "react-ui-v3",
        message: [
          "npm ci --no-audit --no-fund || node ../react-ui/scripts/verify-build.mjs ci-failed",
          "node ../react-ui/scripts/verify-build.mjs build"
        ],
        on: [{
          event: "/\\[build-verify\\] FAIL/",
          break: true
        }]
      }
    },
    {
      method: "shell.run",
      params: {
        // Pinokio's npm.cmd can run node through an absolute wrapper path,
        // while npm run scripts look up `node` through PATH. Add the bundled
        // Node directory explicitly so Vite can start on a clean shell and on
        // machines whose global PATH does not contain Pinokio's Node runtime.
        env: {
          PATH: [
            "{{path.resolve(cwd, '../../bin/miniforge')}}",
            "{{path.resolve(cwd, '../../bin/miniconda')}}",
            "{{(envs.PATH || envs.Path || '')}}"
          ]
        },
        path: "react-ui",
        message: [
          // package-lock.json is shipped with the project. npm ci makes the
          // frontend install deterministic on a fresh machine, installs the
          // platform-specific optional build binary selected by npm, and fails
          // closed when the lockfile disagrees with package.json. ci-failed
          // prints the break marker: node_modules left by an earlier install
          // would otherwise pass the vite check and build against stale modules.
          "npm ci --no-audit --no-fund || node scripts/verify-build.mjs ci-failed",
          // Name the missing vite binary here instead of letting the next
          // line fail with the shell's "'vite' is not recognized".
          "node scripts/verify-build.mjs vite",
          "npm run build",
          "node scripts/verify-build.mjs dist"
        ],
        // Pinokio does not stop a script because a command in a shell failed.
        // verify-build.mjs prints this marker, and the break keeps the later
        // steps (and the completion marker) from running on a broken build.
        on: [{
          event: "/\\[build-verify\\] FAIL/",
          break: true
        }]
      }
    },
    {
      method: "shell.run",
      params: {
        path: "app",
        message: ["python install_state.py stage --stage pytorch_gpu_runtime"]
      }
    },
    {
      method: "script.start",
      params: {
        uri: "torch.js",
        params: {
          venv: "env",
          path: "app",
        }
      }
    },
    {
      method: "shell.run",
      params: {
        path: "app",
        message: ["python install_state.py stage --stage support_dependencies"]
      }
    },
    // torch.js is intentionally allowed to own the PyTorch install, but
    // InsightFace's native bindings cannot run with NumPy 2.x. Re-assert the
    // compatible version after torch.js so an existing or newly provisioned
    // environment cannot finish with an unusable NumPy ABI.
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install numpy==1.26.4"
        ]
      }
    },
    // Segment Anything 2 (tracked mask engine). Installed AFTER torch.js so it
    // reuses the torch installed there: --no-deps + only its pure-Python deps so
    // the torch/numpy/cv2 already in the env are never touched.
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install --no-deps sam2 hydra-core omegaconf==2.3.0 iopath portalocker antlr4-python3-runtime==4.9.3"
        ]
      }
    },
    // TAPNext++ point tracker (PyTorch code only), pinned to a reviewed commit.
    // --no-deps is required: tapnet's own dependency list is JAX, haiku, optax
    // and opencv-python. einops, all its torch path needs, is in requirements.txt.
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install --no-deps git+https://github.com/google-deepmind/tapnet.git@ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b"
        ]
      }
    },
    // onnxconverter-common (FP16 model conversion, roop/processors/frame/
    // inference_engine.convert_onnx_fp16). --no-deps: its releases pin an old
    // protobuf, which would downgrade the env's; numpy/onnx/packaging are
    // already installed.
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install --no-deps onnxconverter-common==1.16.0"
        ]
      }
    },
    // Seed default configuration from main device so every new user starts with
    // TensorRT provider, mixed precision mode, and optimized look/performance settings.
    {
      when: "{{!exists('app/config.yaml') && exists('app/default_config.yaml')}}",
      method: "fs.copy",
      params: {
        src: "app/default_config.yaml",
        dest: "app/config.yaml"
      }
    },
    {
      method: "shell.run",
      params: {
        path: "app",
        message: ["python install_state.py stage --stage runtime_verification"]
      }
    },
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          // --require-extras: the manifest below is the install-complete
          // marker, so it must also depend on the --no-deps installs above
          // (SAM 2, tapnet, onnxconverter-common), whose failures Pinokio ignores.
          "python verify_ort.py --manifest-out .runtime-verification.json --require-extras"
        ]
      }
    },
    {
      method: "shell.run",
      params: {
        path: "app",
        message: ["python install_state.py commit --manifest .runtime-verification.json --require-react-build"]
      }
    },
    // A failed update blocks rendering until an install repairs it. This checks the repair and lifts the block.
    {
      when: "{{exists('.update-transaction.json') && exists('.pinokio-install-ready.json')}}",
      method: "shell.run",
      params: {
        path: "app",
        message: ["python update_manager.py repair-complete --if-needed"]
      }
    }
  ]
}
