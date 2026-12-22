# What a finished video promises, and how it is checked

Code: `app/roop/finalize_output.py`, `vfr_timing.py`, `mp4_timing.py`, `util_ffmpeg.py`, `pts_rescale.py`, `provenance_v2.py`, `app/post_swap.py`. Tests: `app/tests/test_p6d_export.py`.

## The three pictures

| Name | What it is |
|---|---|
| Plate | The source frame as decoded. Nothing outside the permitted area may differ from it. That is exact **before** encoding only. |
| Intermediate | The encoder's file, without sound, at an even frame rate. |
| Output | The intermediate with the source's frame times, sound and tags. A lossy codec also changes pixels outside the swap. |

The source file is only ever read.

## Frames and time

- **Which frames count:** the ones a player shows. A clip cut without re-encoding keeps frames before its start and hides them with an edit list; ffprobe flags them `D`.
- **When a frame is shown:** its PTS as an exact fraction, counted from the start of the file. Frame number / fps is used only if every frame sits on that grid to 1 ms.
- **Order:** by PTS. B-frames are stored in another order.
- **Trimmed render:** time 0 is its first frame. **Untrimmed render:** the source's own start offsets stay.
- **Rounding:** MP4 times are written on a 1/90000 s grid, to the nearest tick. MKV and WebM hold whole milliseconds. `pts_rescale.rescale_all` refuses two frames on one tick.
- **If the times cannot be carried over,** the file keeps an even rate, and the render log and the receipt say so.

## Sound

- Stream-copied where the container allows it, otherwise AAC. An untrimmed copy keeps the source's packets.
- It starts as long after (or before) the picture as in the source, plus the shift you set, to within one frame. Sound that is encoded again starts with silence instead of a gap.
- A range in which the source has no sound gives a file without sound, and the log and the receipt say so.
- Only the **first** audio track is kept. The render log and the receipt say when there were more.

## Tags

- Colour matrix, primaries, transfer and range must survive. Rotation is copied from the source.
- **The place of filming is removed** (any tag named location, ISO6709, GPS or ©xyz). Title, date and camera stay.
- HDR (PQ, HLG) is kept by the render itself (`docs/HDR_PIPELINE.md`). Upscaling and interpolation work in 8 bits and are refused for it.

## When a video counts as finished

`finalize_render` decodes the whole file, picture and sound, and refuses it when

1. the decoder reports an error, or the number of frames is not what was asked for and encoded;
2. two frames share a time, or a re-stamped frame is more than 2 ms from its time in the source;
3. the sound is missing, starts more than one frame off, or ends more than 0.1 s early;
4. a colour tag changed.

A rotation that could not be copied is not refused; the log and the receipt say that the picture may play sideways.

A refused render keeps its intermediate and does not count as finished.

**Upscaling and interpolation** run on the finished video. Their result takes its place only if it passes the same kind of check. Otherwise the finished video stays and the job says why.

## The receipt

Signed inside `<output>.provenance.json`, under `manifest.settings.export`. The program builds it with `export_receipt`; P8 reads it from there.

| Field | Meaning |
|---|---|
| `schema_version`, `output_sha256` | 1, and the hash of the published bytes. It must equal the manifest's own hash. |
| `kind` | `video`, or `image` (then only `width`, `height` and `frames`) |
| `frames`, `timebase` | counted by decoding |
| `timing` | `against` the source or an even rate, and `max_error_ms` |
| `audio_samples`, `audio_rate`, `audio_tracks` | samples decoded (null without sound); tracks `kept` and in the `source` |
| `rotation`, `sample_aspect_ratio`, `color` | what a player needs to show it properly |
| `notes` | what the file does not carry over from the source |
| `checked_with` | the FFmpeg command, without folders |

The hash is in a separate file, so no file contains its own hash.

**What the signature means:** "these bytes are the ones this PC finished". It does not prove who made it, that the people agreed, or that the swap looks good. The states are: signed here and unchanged, signed with another key
and unchanged, labelled but not signed, no receipt, and changed or invalid. The key belongs to the user account and is made on first use. The older manifest inside a video (`face_engine/pipeline/provenance.py`) covers itself only, so a
video that carries just that is reported as not verified. C2PA is not built.

## Signing key: backup, rotation, revocation

Everything is in `%LOCALAPPDATA%\roop-ultimate\` (`~/.config/roop-ultimate/` elsewhere). Nothing there belongs in git or in a shared folder.

| File | What it is |
|---|---|
| `provenance-v2-ed25519.key` | the private signing key, 32 bytes. Anyone who has it can sign as this PC. |
| `provenance-v2-trusted.json` | `trusted`: public keys this PC accepts. `revoked`: key IDs it no longer accepts. |

- **Back up** both files somewhere private. A lost key cannot be rebuilt; files it signed then show as signed by a key this PC does not trust.
- **Rotate:** move the key file aside. The next render makes a new one. Files signed by the old key stay trusted.
- **Revoke** a key that may have been copied: add its `key_id` (written in every receipt) to `revoked`. Files it signed are then shown as untrusted, and if it is the current key the next render makes a new one. Revocation is local to this PC.
- **Trust another PC:** add its receipt's `public_key` to `trusted`. There is no trust on first use: a key is trusted only if this PC signed with it or you added it.
- A damaged key file stops signing (the error names the file) but not checking. A damaged trust list stops signing too, and nothing shows as trusted until it is repaired or deleted: a revocation may have been in it.

A platform export or a join gets its own receipt only if every input is signed by a key this PC trusts, before and after the copy is made. Editor transform and upscale take any file you give them, so their receipt says only that this PC made these bytes.

## Limits

- Output is MP4, MOV, M4V, MKV or WebM. An AVI output is refused at the check (it already was): it comes out one frame too long.
- How far the codec changes pixels outside the swap is not measured per render.
- Checking takes one full decode, so it grows with the length of the video.
- On a clip with uneven frames, the preview can show the neighbour of the frame asked for. The render is not affected.
