# Notices and attribution

## Independence

**Roop Ultimate is an independent project.** It is not affiliated with,
sponsored by, endorsed by, or connected to any other project, organisation or
individual, including the upstream projects credited below. Those projects are
credited because this software began as a derivative of their code, which their
licence requires and which is a statement of history — not of any ongoing
relationship. Do not direct support requests, bug reports or any other
correspondence about Roop Ultimate to them.

Roop Ultimate has its own repository, its own launcher, its own React user
interface, its own release numbering, and no runtime or install-time dependency
on any upstream project's repository, releases or infrastructure.

## Licence

Roop Ultimate is licensed under the **GNU Affero General Public License,
version 3** — see [`LICENSE`](LICENSE) for the full text.

This is not a choice; it is inherited. The code this project grew from is
AGPL-3.0, and the AGPL requires that derivative works be licensed as a whole
under the same terms, with the original copyright notices preserved. Renaming a
project, rewriting its interface or replacing large parts of it does not change
that, and removing the notices would be a licence violation rather than a
rebrand.

What the AGPL does **not** do, and what is worth being clear about given how
this project is distributed:

- It does not require you to publish anything. You may keep this repository
  private and modify it privately for as long as you like.
- Its obligations attach when you **convey** the software — that is, when you
  give a copy to someone else. Adding a collaborator to a private repository is
  conveying it to that person. They receive the same AGPL rights you have.
- Section 13 additionally applies if you let people **interact with it over a
  network**: those users must be offered the corresponding source. Running it
  locally for yourself does not trigger this.
- You cannot add licence terms that restrict what a recipient may do with the
  code. You are, however, under no obligation to give a copy to anyone in the
  first place — access control is what limits distribution here, not the
  licence.

## Attribution

Roop Ultimate derives, through successive forks, from:

- **roop** — <https://github.com/s0md3v/roop>, AGPL-3.0
- **roop-unleashed** — <https://github.com/C0untFloyd/roop-unleashed>, AGPL-3.0

Copyright in those portions remains with their respective authors. Extensive
modifications, additions and replacements in this repository are copyright the
Roop Ultimate contributors and are released under the same licence.

### Statement of changes (AGPL-3.0 §5(a))

This version differs substantially from the code it derives from. In summary:

- A new React user interface (`react-ui/`) and a FastAPI backend (`app/api.py`),
  replacing the original Gradio interface as the default entry point. The Gradio
  interface remains in `app/ui/` as a frozen legacy path.
- A Pinokio launcher (`install.js`, `start.js`, `pinokio.js`) that installs and
  runs the application without reference to any upstream repository.
- A rebuilt face-detection stage, including temporal detection, identity
  tracking, orientation handling and multi-face demarcation.
- Additional and reworked swap models, mask engines and enhancers, with a
  session-pooling layer for TensorRT multi-context execution.
- A measurement and benchmarking suite under `app/tests/`.

The commit history in this repository is the authoritative and complete record
of what changed.

## Third-party models and weights

This software downloads and runs machine-learning models that are **not** part of
this project and are **not** covered by this project's licence. Each carries its
own licence and its own restrictions, some of which prohibit commercial use.
Obtaining and complying with those terms is the responsibility of whoever runs
the software.

### VisoMaster

The `InStyleSwapper256` (Version A / B / C) and `CSCS` swap models, together with
CSCS's `cscs_arcface_model` recognizer and `cscs_id_adapter`, are obtained from
the VisoMaster asset release at
<https://github.com/visomaster/visomaster-assets>. VisoMaster is licensed
**GPL-3.0**; this project is AGPL-3.0, with which GPL-3.0 material may be
combined. The model files themselves are downloaded at run time and are not
redistributed here.

The integration code in this repository — the registry entries, the `cscs_dual`
identity path and the alignment/normalization values — was written for this
project against the published models. The parameters that upstream documentation
did not settle (InStyleSwapper's alignment template, and its input/output
normalization) were determined by measurement here; the evidence is recorded
beside the entries in `app/roop/processors/FaceSwapInsightFace.py`.

### FaceFusion (HyperSwap & Alpha)

The `HyperSwap 1a/1b/1c` (256px and 512px variants) and `Alpha 256` face swapper models
are obtained from upstream FaceFusion model releases (e.g. `facefusion/models-3.3.0`
at <https://huggingface.co/facefusion/models-3.3.0>). They carry the FaceFusion model
licence terms (research and non-commercial usage restrictions as specified upstream).
The model weights are downloaded lazily at runtime and are not distributed as part
of this repository.

### ReSwapper

The `ReSwapper 128` and `ReSwapper 256` swap models are open reproductions developed
by netrunner-exe (<https://huggingface.co/netrunner-exe/Insight-Swap-models-onnx>),
trained to operate with InsightFace identity embeddings and licensed under InsightFace
non-commercial research terms. These models are downloaded at runtime into local storage
and are not bundled with this source tree.

### Tracking: SAM 2, SAMURAI, TAPNext++ and NeuFlow v2

- **SAM 2** (<https://github.com/facebookresearch/sam2>), copyright Meta Platforms, Inc., code and checkpoints Apache-2.0.
  Two functions of `app/roop/samurai_sentry.py` follow its `sam2_base.py`.
- **SAMURAI** (<https://github.com/yangchris11/samurai>), Apache-2.0. Credited for its motion-aware memory selection
  on top of SAM 2, which `app/roop/samurai_sentry.py` implements from the paper. No SAMURAI code or weights are included.
- **TAPNext++ / BootsTAPNext** (<https://github.com/google-deepmind/tapnet>), copyright Google LLC, code and
  checkpoints Apache-2.0. Only the PyTorch code is used. TAPNext++ was fine-tuned on PointOdyssey, whose project
  page states CC BY-NC-SA 4.0 for the data (its Hugging Face card says MIT).
- **NeuFlow v2** (<https://github.com/neufieldrobotics/NeuFlow_v2>), Apache-2.0. The ONNX export is from
  <https://github.com/ibaiGorordo/ONNX-NeuFlowV2-Optical-Flow>, MIT. The "mixed" weights were trained on sets that
  include KITTI, which is CC BY-NC-SA 3.0.

### 3D head: ICT-FaceKit Light

The optional `geometry_mode: 3d_ict_scaffold` uses the head shapes of **ICT-FaceKit** (<https://github.com/ICT-VGL/ICT-FaceKit>),
the light model that is published on GitHub, MIT License, Copyright (c) 2020 USC Institute for Creative Technologies.
`tools/pack_ict_facekit.py` packs them on your computer into `app/models/ict_facekit_shell_v1.npz`, which keeps this
notice. The file is not part of this repository. The larger model that USC hands out under other terms is not used.

The weights are not part of this repository. The licences above are the publishers' own statements about their code and
weights; the terms of the training data are noted because they may matter for commercial use.

## Intended use

This software performs face replacement in images and video. Use it only on
material you have the right to use, and only with the informed consent of the
people whose likenesses are involved. Do not use it to create sexual content of
anyone without their consent, to impersonate real people, to produce
misinformation, or for anything unlawful in your jurisdiction. Many
jurisdictions specifically regulate synthetic media; where required, label
output as synthetic.
