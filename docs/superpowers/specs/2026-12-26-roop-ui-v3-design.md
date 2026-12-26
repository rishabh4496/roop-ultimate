# React UI 3.0 design

**Goal.** A third client at `/v3/` with every job 2.0 can do, a new look, and per-frame work kept out of React. 1.0 and 2.0 stay
untouched and 2.0 stays the default.

**The risk that decides the architecture.** The first 2.0 re-derived the engine contract and could not create a job. So:

1. `@engine` imports 1.0's logic modules (API client, payload builders, telemetry hooks). Never copied, never its JSX or CSS.
2. 2.0's own logic modules (`react-ui-v2/src/engine/*` and the pure models beside its screens) are proven but may not be imported
   from 3.0. They are **ported** to strict TypeScript with the same behaviour and the same reasons in comments. Markup and CSS are not.
3. `app/tests/test_ui_v3_capability.py` walks the imports from `src/main.tsx` and fails when a required route is unreachable.

**Three tiers of state.** Component state; `useStudio` / `useRun` (Zustand) for what the engine and the user agree on, plus TanStack
Query for lists the server owns; `transientStore` for anything per frame.

**Consent.** The terms gate, preview authorization, live-camera consent and the two-step dialog carry over from 2.0 unchanged in meaning.

**Not built.** No light theme, no 2.0 workstation-style layouts or theme palettes, no boot animation: nothing in the brief asks for them.
