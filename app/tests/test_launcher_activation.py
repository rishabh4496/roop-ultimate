"""The launcher must open the React client, and start.js must resolve onto it.

WHY THIS EXISTS.  `start.js` re-exports `start_react.js` and the Pinokio
menu's default action starts it.  Both `react-ui-v2` and `react-ui` are
installed/built by the launcher scripts, and `react-ui` remains referenced for
shared build verification and fallback compatibility.

The assertions that survived the two-client era are the ones that were never
about which client won:

  * the Pinokio menu's default action must actually start something, and it
    must be the client `start.js` re-exports -- these drifted apart once
    already, and the menu then offered a Terminal for the wrong process;
  * `pinokio.js` must claim a running `start.js`, or the Terminal button
    launches a SECOND copy of the whole stack instead of showing the running
    one;
  * the URL-capture pattern (regex event -> `local.set`) is this project's
    Pinokio contract and is what surfaces the "Open" action at all.

These are text-level assertions because Pinokio scripts are configuration:
there is no Python surface to exercise, and the failure mode is a missing
entry rather than a wrong return value.
"""

import os
import re
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read(name):
    with open(os.path.join(_ROOT, name), encoding="utf-8") as handle:
        return handle.read()


class LauncherActivationTests(unittest.TestCase):
    def test_start_js_launches_the_production_client(self):
        self.assertIn("require('./start_react.js')", _read("start.js"))

    def test_the_launch_scripts_still_exist(self):
        for name in ("start_react.js", "start_legacy.js"):
            self.assertTrue(os.path.isfile(os.path.join(_ROOT, name)), name)

    def test_the_launcher_targets_the_react_client(self):
        self.assertIn('path: "react-ui"', _read("start_react.js"))

    @staticmethod
    def _idle_menu():
        """The installed-and-nothing-running branch.

        Anchored on the idle menu's own 'Start Legacy UI' LABEL, which is
        unique to that branch -- the running-legacy branch says 'Open Legacy
        UI' and reaches start_legacy.js by href only.  A
        naive last-`} else {` slice lands on the NOT-installed branch (whose
        only action is Install) and would pass or fail for the wrong reason.
        """
        menu = _read("pinokio.js")
        anchor = menu.index('text: "Start Legacy UI"')
        start = menu.rindex("return [{", 0, anchor)
        return menu[start:menu.index("]", anchor)]

    def test_the_default_menu_action_starts_the_production_client(self):
        idle = self._idle_menu()
        first = idle.index("href:")
        self.assertIn("start_react.js", idle[first:first + 60],
                      "the default idle action must start the production client")
        self.assertIn("default: true", idle[:first])

    def test_pinokio_resolves_a_running_start_js_as_the_client_it_launches(self):
        """The menu's branch detection must agree with what start.js re-exports.

        `start.js` is a thin re-export, so a running `start.js` has to be
        resolved onto the client it launches for both `info.local()` and the
        Terminal href. That mapping lives in `pinokio.js` and is easy to leave
        behind: while two clients existed, rolling the default back to V1
        without updating this line meant a running V1 process was still
        resolved as V2 and the menu offered a "Terminal - React UI 2.0" for it.
        There is one client now, so the assertion is that the resolver claims a
        running start.js at all -- without it, the Terminal button starts a
        SECOND copy of the whole stack instead of showing the running one.
        """
        self.assertIn("require('./start_react.js')", _read("start.js"))
        self.assertIsNotNone(
            re.search(r'start_react_script\s*=.*?info\.running\("start\.js"\)',
                      _read("pinokio.js"), re.S),
            "pinokio.js must resolve a running start.js onto the React client")

    def test_install_and_reset_cover_the_client(self):
        self.assertIn("react-ui", _read("install.js"))
        self.assertIn("react-ui", _read("reset.js"))
        self.assertIn("react-ui-v3", _read("install.js"))
        self.assertIn("react-ui-v3/node_modules", _read("reset.js"))
        self.assertIn("react-ui-v3/dist", _read("reset.js"))

    def test_partial_install_cannot_be_marked_as_ready(self):
        menu = _read("pinokio.js")
        self.assertIn('.pinokio-install-complete.json', menu)
        self.assertIn('react-ui/dist/index.html', menu)
        self.assertIn('react-ui-v3/dist/index.html', menu)

    def test_frontend_install_is_lockfile_driven_and_repairable(self):
        install = _read("install.js")
        update = _read("update.js")
        start = _read("start_react.js")
        self.assertIn('npm ci --no-audit --no-fund', install)
        self.assertIn('npm ci --no-audit --no-fund', update)
        self.assertIn('!exists(\'react-ui/node_modules/vite/bin/vite.js\')', start)
        self.assertIn('!exists(\'react-ui-v3/node_modules/vite/bin/vite.js\')', start)
        self.assertIn('react-ui-v3', install)
        self.assertIn('react-ui-v3', update)
        self.assertIn('install_state.py begin', install)
        self.assertIn('install_state.py commit --manifest', install)
        self.assertIn('fs.rm', _read("reset.js"))

    def test_frontend_build_is_lockfile_strict_and_verified_on_every_path(self):
        """`npm ci` must fail closed on lockfile drift instead of falling back to
        `npm install --legacy-peer-deps`. Every path that builds must check vite
        before building and the output after, and stop on the marker."""
        strict_ci = 'npm ci --no-audit --no-fund'
        legacy_fallback = 'npm install --no-audit --no-fund --legacy-peer-deps'
        for name in ('install.js', 'update.js'):
            with self.subTest(script=name):
                src = _read(name)
                vite_cmd = ('node scripts/verify-build.mjs vite' if name == 'install.js'
                            else 'node ../react-ui/scripts/verify-build.mjs vite')
                dist_cmd = ('node scripts/verify-build.mjs dist' if name == 'install.js'
                            else 'node ../react-ui/scripts/verify-build.mjs dist')
                fail_marker = r'\\[build-verify\\] FAIL' if name == 'install.js' else r'\\[update\\] FAIL'
                self.assertIn(strict_ci, src)
                self.assertNotIn(legacy_fallback, src)
                self.assertIn(vite_cmd, src)
                self.assertIn(dist_cmd, src)
                self.assertIn(fail_marker, src)
                self.assertLess(src.index(vite_cmd), src.index('npm run build'))
                self.assertLess(src.index('npm run build'), src.index(dist_cmd))
                # The marker is what unlocks Start; it must itself refuse a missing UI.
                self.assertIn('install_state.py commit --manifest .runtime-verification.json'
                              ' --require-react-build', src)
        start = _read('start_react.js')
        self.assertIn(strict_ci, start)
        self.assertNotIn(legacy_fallback, start)
        self.assertIn('node scripts/verify-build.mjs dist', start)
        self.assertIn('react-ui-v3', start)
        self.assertIn(r'\\[build-verify\\] FAIL', start)
        self.assertTrue(os.path.isfile(os.path.join(_ROOT, 'react-ui', 'scripts', 'verify-build.mjs')))

    def test_install_commit_depends_on_the_no_deps_installs(self):
        """sam2 and onnxconverter-common are installed with --no-deps after torch.js;
        a failure of those commands is invisible to Pinokio, so the manifest check
        must import them."""
        self.assertIn('verify_ort.py --manifest-out .runtime-verification.json --require-extras',
                      _read('install.js'))

    def test_update_follows_the_checked_out_branch_not_main(self):
        """A hard-coded `checkout main`/`pull origin main` pinned every device to
        a main that was 18 commits behind the working branch."""
        update = _read("update.js")
        self.assertIn("update_manager.py apply", update)
        self.assertNotIn("git checkout main", update)
        self.assertNotIn("origin main", update)

    def test_insightface_numpy_compatibility_is_repaired_on_all_paths(self):
        self.assertIn('numpy==1.26.4', _read('app/requirements.txt'))
        self.assertIn('numpy==1.26.4', _read('install.js'))
        self.assertIn('numpy==1.26.4', _read('update.js'))
        self.assertIn('numpy==1.26.4', _read('start_react.js'))

    def test_backend_preflight_failure_cannot_publish_a_fake_url(self):
        start = _read('start_react.js')
        self.assertIn('"break": true', start)
        menu = _read('pinokio.js')
        self.assertIn('has_valid_url', menu)
        self.assertIn('typeof local.url === "string"', menu)

    def test_the_url_capture_pattern_is_intact(self):
        """The project's Pinokio contract: capture the URL, set it via local.set."""
        text = _read("start_react.js")
        self.assertTrue(re.search(r'"event":\s*"/\(http', text))
        self.assertIn('url: "{{input.event[1]}}"', text)
        self.assertIn('method: "local.set"', text)


if __name__ == "__main__":
    unittest.main()
