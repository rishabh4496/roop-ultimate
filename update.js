module.exports = {
  run: [{
    // Use the manifest, staging and health-gated updater. `sync` bypasses those
    // checks and can stash tracked owner changes before fast-forwarding.
    method: "shell.run",
    params: {
      path: "app",
      message: ["python update_manager.py apply", "python -c \"print('[update] STEP_OK apply')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK apply/", kill: true }]
    }
  }, {
    // Keep an already-ready install available when the gated updater refuses a candidate.
    // Only invalidate readiness after apply establishes a valid source/update transaction.
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py begin --stage update || python update_manager.py post-fail --message install_state_begin", "python -c \"print('[update] STEP_OK install_state_begin')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK install_state_begin/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage git_update || python update_manager.py post-fail --message git_update_stage", "python -c \"print('[update] STEP_OK git_update_stage')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK git_update_stage/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage python_requirements || python update_manager.py post-fail --message python_requirements_stage", "python -c \"print('[update] STEP_OK python_requirements_stage')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK python_requirements_stage/", kill: true }]
    }
  }, {
    // Write the mutation intent durably before invoking any Python/Node package manager.
    method: "shell.run",
    params: {
      path: "app",
      message: ["python update_manager.py post-mutation-start || python update_manager.py post-fail --message mutation_intent", "python -c \"print('[update] STEP_OK mutation_fence')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK mutation_fence/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: ["uv pip install -r requirements.txt || python update_manager.py post-fail --environment-mutated --message python_requirements_install", "python -c \"print('[update] STEP_OK python_requirements_install')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK python_requirements_install/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage pytorch_gpu_runtime || python update_manager.py post-fail --environment-mutated --message pytorch_stage", "python -c \"print('[update] STEP_OK pytorch_stage')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK pytorch_stage/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: ["python provision_runtime.py || python update_manager.py post-fail --environment-mutated --message pytorch_gpu_runtime", "python -c \"print('[update] STEP_OK pytorch_gpu_runtime')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK pytorch_gpu_runtime/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage support_dependencies || python update_manager.py post-fail --environment-mutated --message support_dependencies_stage", "python -c \"print('[update] STEP_OK support_dependencies_stage')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK support_dependencies_stage/", kill: true }]
    }
  }, {
    // Repair older environments that were installed before the InsightFace
    // NumPy constraint was pinned, without requiring a destructive reset.
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: ["uv pip install numpy==1.26.4 || python update_manager.py post-fail --environment-mutated --message numpy_constraint_install", "python -c \"print('[update] STEP_OK numpy_constraint_install')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK numpy_constraint_install/", kill: true }]
    }
  }, {
    // Keep parity with install.js for tracked masking (SAM 2) and FP16
    // conversion without touching torch / numpy / cv2 / protobuf.
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: ["uv pip install --no-deps sam2 hydra-core omegaconf==2.3.0 iopath portalocker antlr4-python3-runtime==4.9.3 || python update_manager.py post-fail --environment-mutated --message support_dependency_install", "python -c \"print('[update] STEP_OK support_dependency_install')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK support_dependency_install/", kill: true }]
    }
  }, {
    // TAPNext++ (PyTorch code only); --no-deps keeps JAX out, as in install.js.
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: ["uv pip install --no-deps git+https://github.com/google-deepmind/tapnet.git@ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b || python update_manager.py post-fail --environment-mutated --message tapnet_install", "python -c \"print('[update] STEP_OK tapnet_install')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK tapnet_install/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: ["uv pip install --no-deps onnxconverter-common==1.16.0 || python update_manager.py post-fail --environment-mutated --message onnxconverter_install", "python -c \"print('[update] STEP_OK onnxconverter_install')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK onnxconverter_install/", kill: true }]
    }
  }, {
    // Rebuild the served clients before publishing the installation manifest.
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage react_build || python update_manager.py post-fail --environment-mutated --message react_build_stage", "python -c \"print('[update] STEP_OK react_build_stage')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK react_build_stage/", kill: true }]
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
      venv: "env",
      path: "app",
      message: [
        "cd ../react-ui-v2 && npm ci --no-audit --no-fund || python ../app/update_manager.py post-fail --environment-mutated --message react_ui_v2_npm_ci",
        "cd ../react-ui-v2 && node ../react-ui/scripts/verify-build.mjs build || python ../app/update_manager.py post-fail --environment-mutated --message react_ui_v2_build",
        "python -c \"print('[update] STEP_OK react_ui_v2_build')\""
      ],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK react_ui_v2_build/", kill: true }]
    }
  }, {
    // Same fail-fast install and build verification as V2. Keep V3 ready before
    // the install manifest is committed and Start becomes available.
    method: "shell.run",
    params: {
      env: {
        PATH: [
          "{{path.resolve(cwd, '../../bin/miniforge')}}",
          "{{path.resolve(cwd, '../../bin/miniconda')}}",
          "{{(envs.PATH || envs.Path || '')}}"
        ]
      },
      venv: "env",
      path: "app",
      message: [
        "cd ../react-ui-v3 && npm ci --no-audit --no-fund || python ../app/update_manager.py post-fail --environment-mutated --message react_ui_v3_npm_ci",
        "cd ../react-ui-v3 && node ../react-ui/scripts/verify-build.mjs build || python ../app/update_manager.py post-fail --environment-mutated --message react_ui_v3_build",
        "python -c \"print('[update] STEP_OK react_ui_v3_build')\""
      ],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK react_ui_v3_build/", kill: true }]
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
      venv: "env",
      path: "app",
      message: [
        // Same sequence and reasoning as install.js: fail closed when the
        // lockfile is out of step with package.json, and fail loudly and
        // early when vite or the build output is missing.
        "cd ../react-ui && npm ci --no-audit --no-fund || python ../app/update_manager.py post-fail --environment-mutated --message react_ui_npm_ci",
        "cd ../react-ui && node ../react-ui/scripts/verify-build.mjs vite || python ../app/update_manager.py post-fail --environment-mutated --message react_ui_vite_check",
        "cd ../react-ui && npm run build || python ../app/update_manager.py post-fail --environment-mutated --message react_ui_build",
        "cd ../react-ui && node ../react-ui/scripts/verify-build.mjs dist || python ../app/update_manager.py post-fail --environment-mutated --message react_ui_dist_check",
        "python -c \"print('[update] STEP_OK react_ui_build')\""
      ],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK react_ui_build/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python update_manager.py ensure-default-config || python update_manager.py post-fail --environment-mutated --message default_config_copy", "python -c \"print('[update] STEP_OK default_config_copy')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK default_config_copy/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py stage --stage runtime_verification || python update_manager.py post-fail --environment-mutated --message runtime_verification_stage", "python -c \"print('[update] STEP_OK runtime_verification_stage')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK runtime_verification_stage/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: ["python verify_ort.py --manifest-out .runtime-verification.json --require-extras || python update_manager.py post-fail --environment-mutated --message runtime_verification", "python -c \"print('[update] STEP_OK runtime_verification')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK runtime_verification/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python install_state.py commit --manifest .runtime-verification.json --require-react-build || python update_manager.py post-fail --environment-mutated --message install_state_commit", "python -c \"print('[update] STEP_OK install_state_commit')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK install_state_commit/", kill: true }]
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: ["python update_manager.py finalize", "python -c \"print('[update] STEP_OK finalize')\""],
      on: [{ event: "/\\[update\\] FAIL/", break: true }, { event: "/\\[update\\] STEP_OK finalize/", kill: true }]
    }
  }]
}
