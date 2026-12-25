# 3D head scaffold (`geometry_mode: 3d_ict_scaffold`)

An invisible 3D head that says where a face is, which way it points and which of two heads is nearer. It never paints skin.
Off by default. `2d_classic` stays what it was, bit for bit, and loads nothing of `app/roop/geometry_3d/`.

## Turning it on

1. Make the head file once: `python tools/pack_ict_facekit.py` (downloads about 130 MB from the ICT-FaceKit repository, packs
   7.8 MB into `app/models/ict_facekit_shell_v1.npz`; needs git, no compiler). With a checkout at hand it works offline, see the script.
2. Settings or Studio, *Geometry mode*: `3d_ict_scaffold`. Or `ROOP_GEOMETRY_MODE=3d_ict_scaffold`.

Without the file, or with a damaged one, the render goes on in `2d_classic`; the log and the Studio's run monitor say so.

## What happens

| When | What | Where |
|---|---|---|
| After tracking, before the swap | The clip is read once more. 68 points on every swapped face, and on whoever is at one, in a session of its own | `stage.Points68` |
| | One head shape per person and shot from up to 24 of its frames | `fitter.fit_identity` |
| | Pose and expression of every frame, solved together, starting from the frame before | `fitter.fit_head` |
| | Points or a finished head that do not lie on the tracker's own five points are thrown away; that frame stays 2D | `stage._on_face` |
| | Five frame average without delay; gaps up to 5 frames bridged, longer ones left to 2D | `fitter.smooth` |
| | 169 plain numbers on the face record, `_head_3d`. The project checkpoint stores them like any other field, so a chunk of a distributed render needs no overlap | `stage.pack` |
| While swapping | The swap ends at the outline of the head, soft at jaw and neck. A poor fit widens it. The swap's own nose and lips may still reach past it | `outline.keep_inside` |
| | The nearer of two swapped heads is painted last, unless SAM 2 saw who is in front | `outline.nearer_last` |

A project solved in one mode is solved again in the other: the mode, the smoothing and the SHA-256 of the head file belong to
the checkpoint. Checkpoints from before this existed count as `2d_classic`.

## Conventions

- Model space: centimetres, x to the person's left (= right in the picture for a frontal face), y up, z out of the face.
- Camera space: OpenCV. x right, y down, z forward, in centimetres. `X_cam = R @ X_model + t`; a frontal face has
  `R = diag(1, -1, -1)` and positive `t[2]`.
- Pixel `(u, v) = (f * x / z + cx, f * y / z + cy)`, `f = 1.2 * max(width, height)`, `(cx, cy)` = middle of the picture. The
  lens is a guess, so depth is only good for comparing heads, and closer than 4 to 20 cm (setting) it is not used.
- `alpha` 100 identity weights, `beta` 53 expression weights in the file's order, 0..1.

## What it brings

Measured on 2026-12-25, RTX 4070, two local facesets, default settings, the same clips with both modes.

- One person (full turn, hand and banana, expressions, open mouth; 840 frames): **almost no difference.** At most 94 pixels of a frame change by more
  than 20 of 255; the 2D edge already ends inside the head. The one place that gets better: beside a hair parting less of the swap model's dark hair lands on the forehead (difference to the film 19 to 25
  in 2D, 7 to 13 in 3D). Zoomed in one sees it, at normal size hardly.
- The first version made it worse where people overlap: in the box of a covered person the 68 point network finds the face in front, the head
  landed there and the swap was gone for 53 of 170 frames. Heads that miss the tracker's points are thrown away since then, and that scene is as in 2D.
- Two people crossing, both swapped (120 frames): the same picture. SAM 2 already knows who is in front; the depth order only decides where it saw nothing.
- The four scenes of the stress suite (`ROOP_STRESS_3D=1`): the same scores as 2D.
- Cost: one more reading of the clip, 1 to 2 seconds for 300 frames of 720p or 1080p (of it 1.2 to 1.8 ms per frame for the equations), then 1.4 to 2.5 ms per face for the edge.
  The regression benchmark (300 frames 1080p, one person, two runs each) goes from 10.7 to 10.0 frames per second, about 7 ms per frame; the same 5.9 GB of video memory. The aim was under 3 ms and is missed.
- So this is a base for later work (lighting, contact, depth), not a better picture today. That is why it is off.

## Tried and left out

- **Skin of the source photos on the 3D head** (texture from the faceset's angles, warped to the target, its fine detail or its middle
  and fine detail blended over the swap). The texture itself looks like the person. On the finished swap it made the picture worse: the photos show a
  face of about 250 pixels, the restored swap has more detail than that, and every small error of the head's shape shows as
  a double hairline, a ghost of an ear or a line along the cheek. 110 to 220 ms per face on the CPU on top of about 100 ms for drawing the head. The code is on
  the branch `experiment/ict-photo-texture`.
- **Weak pull towards an ordinary face.** 68 points say little about the cheeks. With a penalty relative to the equations the head puffed up its
  cheeks and opened its mouth to explain single points, at the same error. The points are now weighed against how much faces and
  expressions really vary (`fitter._NOISE`, `_EXPRESSION`).
- **Pose first, expression after, in turns.** 5 to 6 ms per frame, and the error on real clips was up to twice as large as solving both together (1.2 to 1.8 ms).
