module.exports = {
  run: [{
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py begin --stage update"]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage git_update"]
    }
  }, {
    // Follow the branch this checkout is on, or main when that branch is only
    // behind main; see update_manager.sync_branch. Stop here when the code did
    // not move: Pinokio ignores exit codes, and the steps below used to rebuild
    // the OLD code and finish as if the update had worked.
    method: "shell.run",
    params: {
      path: "app",
      message: ["python update_manager.py sync"],
      on: [{
        event: "/\\[update\\] FAIL/",
        break: true
      }]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage python_requirements"]
    }
  }, {
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: "uv pip install -r requirements.txt"
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage pytorch_gpu_runtime"]
    }
  }, {
    method: "script.start",
    params: {
      uri: "torch.js",
      params: {
        venv: "env",
        path: "app",
      }
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage support_dependencies"]
    }
  }, {
    // Repair older environments that were installed before the InsightFace
    // NumPy constraint was pinned, without requiring a destructive reset.
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: "uv pip install numpy==1.26.4"
    }
  }, {
    // Rebuild both clients before publishing the installation manifest.
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage react_build"]
    }
  }, {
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
        "npm ci --no-audit --no-fund || npm install --no-audit --no-fund --legacy-peer-deps",
        "node ../react-ui/scripts/verify-build.mjs build"
      ],
      on: [{
        event: "/\\[build-verify\\] FAIL/",
        break: true
      }]
    }
  }, {
    method: "shell.run",
    params: {
      env: {
        PATH: [
          "{{path.resolve(cwd, '../../bin/miniforge')}}",
          "{{path.resolve(cwd, '../../bin/miniconda')}}",
          "{{(envs.PATH || envs.Path || '')}}"
        ]
      },
      path: "react-ui",
      message: [
        // Same sequence and reasoning as install.js: fall back when the
        // lockfile is out of step with package.json, and fail loudly and
        // early when vite or the build output is missing.
        "npm ci --no-audit --no-fund || npm install --no-audit --no-fund --legacy-peer-deps",
        "node scripts/verify-build.mjs vite",
        "npm run build",
        "node scripts/verify-build.mjs dist"
      ],
      on: [{
        event: "/\\[build-verify\\] FAIL/",
        break: true
      }]
    }
  }, {
    when: "{{!exists('app/config.yaml') && exists('app/default_config.yaml')}}",
    method: "fs.copy",
    params: {
      src: "app/default_config.yaml",
      dest: "app/config.yaml"
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage runtime_verification"]
    }
  }, {
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: [
        "python verify_ort.py --manifest-out .runtime-verification.json"
      ]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py commit --manifest .runtime-verification.json --require-react-build"]
    }
  }]
}
