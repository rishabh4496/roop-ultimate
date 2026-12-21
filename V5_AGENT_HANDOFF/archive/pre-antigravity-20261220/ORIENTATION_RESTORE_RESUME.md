# Historical P2A orientation context

Updated UTC: 2026-12-20 17:02 UTC.

This document preserves prior P2A geometry and focused-test notes. It is not the current resume stage. The current whole-prefix validator must be rerun against current bytes before choosing any stage. See CURRENT_CHECKPOINT.md and CLAUDE_CODE_PROMPT.md.

## Previously recorded focused P2A evidence

Earlier handoff snapshots recorded an orientation suite of 255 passed, 1 warning and a synthetic ROI resize regression of 62 passed. Those are historical focused results. They do not establish P2A stage acceptance, real-media behavior, hardware performance, or the current accepted prefix.

## Geometry contract preserved from the prior handoff

Use playbook V5 lines 383-395, especially line 390. Center coordinates use W-1/H-1. Clockwise 90 degrees maps (x,y) to (H-1-y,x); 180 degrees maps to (W-1-x,H-1-y); clockwise 270 degrees maps to (y,W-1-x). Quarter turns swap output dimensions. Half-open boxes use W/H, transform all four corners, then clip. Resize uses actual rounded per-axis sx=W'/W and sy=H'/H with the verified kernel convention.

## Re-entry rule

Do not work on or accept P2A until the current validator confirms the preceding manifest stages and P2A's dependencies. Recheck the actual P2A code, required tests, receipt and independent review at that time.
