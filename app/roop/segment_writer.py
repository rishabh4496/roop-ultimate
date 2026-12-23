"""Crash/abort-resumable video encoding via finalized segment files.

Problem: the in-memory pipeline encodes straight into one long ffmpeg pipe. If
the process dies mid-render (power loss, driver reset, accidental window kill),
the temp file has no trailer (moov atom) and every already-encoded frame is
lost — a 10-hour run restarts from zero.

Fix: SegmentedVideoWriter is a drop-in replacement for FFMPEG_VideoWriter that
rotates the encode into numbered segment files, closing (finalizing) each one
every ROOP_RESUME_CHUNK frames (default 1000) and recording it in a manifest
JSON next to the output. Because each completed segment is a valid playable
file, a crash can only ever lose the in-progress segment. On the next run with
the same source/trim/settings, run_batch_inmem reads the manifest, skips the
already-encoded frames, and continues; when the run completes, the segments are
losslessly concatenated (ffmpeg concat demuxer, stream copy) into the expected
single temp video and cleaned up, so everything downstream (audio restore, the
upscale second pass, template naming) is unchanged.

A deliberate Stop is finalized exactly like a completed run: the segments are
concatenated into the temp video, the parts and manifest are deleted, and
batch_process still mixes the audio back and applies the output template — so
stopping yields one properly named partial video, not a pile of parts. Set
ROOP_RESUME_KEEP=1 to keep the parts after a Stop so it can be resumed later
(a crash never reaches the cleanup, so crash-resume works either way).

Disable with ROOP_RESUME=0. Segment files start with '.' so the output-folder
scans (e.g. the upscale pass's _outputs_since) ignore them.
"""
from roop.degrade import swallowed as _swallowed

import errno
import gc
import glob
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import threading

import roop.globals
from roop.ffmpeg_writer import FFMPEG_VideoWriter, FFMPEG_BINARY
from roop import video_io_hw as _video_io_hw
from roop.video_stream import NVHardwareVideoWriter, hardware_stream_enabled
# These lines are emitted from INSIDE the encode thread, where a raised
# exception is not a bad log line but a dead writer — and a dead writer leaves
# every producer blocked on a bounded queue. bar_write already exists for
# exactly this: it degrades unprintable characters instead of raising. Bare
# print() here bypassed it, and a decorative check-mark on a non-UTF-8 console
# was enough to stop a 2400-frame render dead at 58%.
from roop.procmgr_runtime import bar_write

MANIFEST_VERSION = 1


# ── Live parts registry ──────────────────────────────────────────────────────
# The parts are the only thing on disk while a long run is in flight, so the UI
# shows them: /api/progress serves this snapshot and the console groups its log
# lines by the part that was open when each line arrived. Purely observational —
# nothing here feeds encoding or resume, which stay driven by the manifest.
#
# Written only by the encoder thread (one writer per run) and read by request
# threads, so the lock guards the list swap, not the per-frame counter.
_parts_lock = threading.Lock()
_parts = []          # finalized, oldest first
_current = None      # the part being written, or None between/after segments
_active_writer = None


def get_active_writer():
    """Return the active SegmentedVideoWriter instance, or None if idle."""
    return _active_writer


def flush_active_writer():
    """Flush and finalize the current segment and encoder cleanly."""
    writer = _active_writer
    if writer is not None:
        writer.flush_checkpoint()
        return True
    return False


def reset_parts():
    """Called at the start of a run — the previous run's parts are gone."""
    global _parts, _current
    with _parts_lock:
        _parts, _current = [], None


def parts_snapshot():
    """[{index, file, frames, first, last, bytes, done}] — finalized parts plus
    the one in progress. Frame numbers are 1-based and absolute for the run
    (a resumed run counts from the frames it inherited, not from 1)."""
    with _parts_lock:
        out = list(_parts)
        cur = dict(_current) if _current else None
    if cur:
        cur["frames"] = cur.pop("_written", 0)
        cur["last"] = cur["first"] + max(0, cur["frames"] - 1)
        out.append(cur)
    return out


def current_part_index():
    """Index of the part being written (1-based), or the count of finished ones
    when nothing is open. 0 before any frame is encoded — used to tag log lines."""
    cur = _current
    if cur:
        return cur["index"]
    return len(_parts)


def manifest_path(target_video: str, tag: str = "") -> str:
    """The list of finished parts. `tag` names the render they belong to, so two jobs on one clip keep apart."""
    return target_video + (f".{tag}" if tag else "") + ".resume.json"


def _listed(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def recorded_stab_block(target_video: str, signature: str):
    """Block size the finished parts of this render were stabilised with (0 = one pass), None when nothing says."""
    tag = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:8] if signature else ""
    for path in (manifest_path(target_video, tag), manifest_path(target_video)):
        listed = _listed(path)
        if listed.get("segments") and listed.get("signature", "") == signature:
            block = listed.get("stab_block")
            return block if isinstance(block, int) and not isinstance(block, bool) and block >= 0 else None
    return None


def forget_merged(target_video: str) -> None:
    """The merged video became the final file: drop the list that would have picked it up after a crash."""
    name = os.path.basename(target_video)
    for path in glob.glob(glob.escape(target_video) + "*.resume.json"):
        if [s.get("file") for s in _listed(path).get("segments") or []] == [name]:
            try:
                os.remove(path)
            except OSError as exc:
                _swallowed("roop/segment_writer.py:forget_merged", exc, "a stale part list stays on disk")


def _sync(path):
    """Make a finished file survive a power cut before anything claims it exists."""
    with open(path, "rb+") as fh:
        os.fsync(fh.fileno())


class _OutputLock:
    """One writer per output file, across programs. The system frees it when a program dies.

    shortcut: on POSIX a program that opened the file just before it was removed could lock the removed one; take a
    directory lock if two installs ever share an output folder there."""

    def __init__(self, target_video):
        self.path = os.path.join(os.path.dirname(target_video) or ".", f".{os.path.basename(target_video)}.lock")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._fh = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._fh.close()
            raise OSError(errno.EBUSY, f"{os.path.basename(target_video)} is already being written by another render") from exc

    def release(self):
        if os.name != "nt":
            os.remove(self.path)
        self._fh.close()
        if os.name == "nt":
            try:
                os.remove(self.path)
            except OSError:
                pass        # another program is asking for it right now


def _segments_that_exist(m: dict, seg_dir: str):
    """Contiguous prefix of manifest segments whose files are actually on disk.
    (A gap means someone deleted a file — everything after it is unusable
    because concat order would break.)"""
    segs, done = [], 0
    first = int(m.get("frame_start", 0) or 0)
    for s in m.get("segments", []):
        fn = s.get("file", "")
        n = int(s.get("frames", 0) or 0)
        if n <= 0 or not fn or fn != os.path.basename(fn):
            break
        # Parts written before "start" existed are placed by their order alone.
        if s.get("start", first + done) != first + done:
            break
        # Size, not just existence. A part can be listed with a frame count and
        # still be EMPTY: an encoder that failed to open swallows everything sent
        # to it ("Nothing was written into output file") while the writer counts
        # the frames it handed over. Inheriting that as valid puts a 0-byte file
        # into the final concat.
        try:
            if os.path.getsize(os.path.join(seg_dir, fn)) <= 0:
                break
        except OSError:
            break
        expected_hash = str(s.get("sha256") or "")
        if expected_hash:
            try:
                from project_checkpoint import file_sha256
                if file_sha256(os.path.join(seg_dir, fn)) != expected_hash:
                    break
            except OSError:
                break
        segs.append({**s, "file": fn, "frames": n})
        done += n
    return segs, done


class SegmentedVideoWriter:
    """FFMPEG_VideoWriter-compatible writer (write_frame/close) with rotation,
    a resume manifest, and final lossless concatenation."""

    tag = ""
    cuts = ()
    _output_lock = None

    @property
    def manifest(self):
        return manifest_path(self.target_video, self.tag)

    stab_block = None          # see record_stab_block

    def __init__(self, target_video, size, fps, codec="libx264", crf=14,
                 source_video="", frame_start=0, frame_end=0, signature="",
                 preset=None, bitrate=None, threads=None,
                 ffmpeg_params=None, colorspace=None, checkpoint_callback=None,
                 lut_path=None, lut_bake=False):
        self.target_video = target_video
        self.size = size
        self.fps = float(fps)
        self.codec = codec
        self._effective_codec = None
        self.crf = crf
        self._dir = os.path.dirname(target_video) or "."
        base, ext = os.path.splitext(os.path.basename(target_video))
        # Parts written before renders had their own names go on under the old ones.
        old = _listed(manifest_path(target_video))
        if signature and not (old.get("segments") and old.get("signature") == signature):
            self.tag = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:8]
        self._seg_prefix = f".{base}{'.' + self.tag if self.tag else ''}.seg"
        self._seg_ext = ext or ".mp4"
        raw_chunk = os.environ.get("ROOP_RESUME_CHUNK")
        if raw_chunk is not None and str(raw_chunk).strip():
            try:
                self.chunk = max(50, int(raw_chunk))
            except ValueError:
                self.chunk = self._default_chunk()
        else:
            self.chunk = self._default_chunk()
        sar = None
        dar = None
        color = None
        if source_video:
            try:
                from roop.capturer import _probe_video
                info = _probe_video(source_video) or {}
                sar = info.get("sar")
                dar = info.get("dar")
                from roop import source_color
                color = source_color.plan_for(info, int(size[1] or 0))
            except (OSError, ValueError, KeyError, AttributeError):
                pass
        self._writer_options = {
            "preset": preset,
            "bitrate": bitrate,
            "threads": threads,
            "ffmpeg_params": ffmpeg_params,
            "colorspace": colorspace,
            "sar": sar,
            "dar": dar,
            "color": color,
            "lut_path": lut_path,
            "lut_bake": lut_bake,
        }
        self._checkpoint_callback = checkpoint_callback
        self.cuts = getattr(getattr(roop.globals, "_segment_spec", None), "cuts", ())
        self._write_lock = threading.RLock()
        self.stab_block = recorded_stab_block(target_video, signature or "")

        # Everything a resume must match on — resuming into a run with different
        # settings/trim/dims would silently mix outputs.
        self._identity = {
            "version": MANIFEST_VERSION,
            "source": os.path.abspath(source_video) if source_video else "",
            "frame_start": int(frame_start),
            "frame_end": int(frame_end),
            "width": int(size[0]),
            "height": int(size[1]),
            "fps": round(self.fps, 3),
            "codec": codec,
            "crf": crf,
            "signature": signature or "",
            # The manifest and journal are JSON: the writers get the ColorPlan itself, the identity its fields.
            "writer_options": {**self._writer_options,
                               "color": dataclasses.asdict(color) if color is not None else None},
        }
        # Only present for a managed HDR render (roop/hdr_pipeline.py), so an
        # SDR manifest written before this key existed still matches (None ==
        # absent) while an HDR run never resumes into SDR parts or back.
        from roop import hdr_pipeline
        _hdr = hdr_pipeline.session_descriptor() if source_video else None
        if _hdr is not None:
            self._identity["hdr"] = _hdr

        global _active_writer
        self._hold_output()
        _active_writer = self
        self.segments, self.resume_frames = self._load_resume()
        self._remove_unlisted_parts()
        self._seg_index = len(self.segments)
        self._writer = None
        self._cur_seg_file = None
        self._cur_frames = 0
        # Absolute frame number (1-based) the next segment starts at. Registering
        # the inherited parts walks this forward to resume_frames + 1, so the
        # parts a user sees are numbered continuously with the video rather than
        # restarting at 1 on a resumed run.
        self._next_first = 1
        reset_parts()
        for i, s in enumerate(self.segments, 1):     # parts inherited by a resume
            self._register(i, s["file"], int(s.get("frames", 0) or 0),
                           done=True, inherited=True)
        self._write_manifest()
        self._notify_checkpoint()   # a crash can leave the project record behind (or ahead of) the parts found here
        self._release_output()      # taken again by the first frame or the merge

    # ── one writer per output ────────────────────────────────────────────────
    def _hold_output(self):
        if self._output_lock is None:
            self._output_lock = _OutputLock(self.target_video)

    def _release_output(self):
        lock, self._output_lock = self._output_lock, None
        if lock is not None:
            lock.release()

    def _remove_unlisted_parts(self):
        """Parts of THIS render that no list vouches for: half written, damaged, or already merged."""
        kept = {s["file"] for s in self.segments}
        for path in glob.glob(os.path.join(glob.escape(self._dir), glob.escape(self._seg_prefix) + "*")):
            name = os.path.basename(path)
            # A clip called "x.seg1" has parts that begin like those of a clip called "x".
            if name not in kept and name[len(self._seg_prefix):].split(".")[0].isdigit():
                try:
                    os.remove(path)
                except OSError as exc:
                    _swallowed("roop/segment_writer.py:unlisted_part", exc, "a leftover part stays on disk")

    # ── UI registry ──────────────────────────────────────────────────────────
    def _register(self, index, filename, frames, first=None, done=False,
                  inherited=False):
        first = self._next_first if first is None else first
        entry = {"index": index, "file": filename, "frames": frames,
                 "first": first, "last": first + max(0, frames - 1),
                 "bytes": self._size_of(filename), "done": done,
                 "inherited": inherited}
        with _parts_lock:
            _parts.append(entry)
        self._next_first = entry["last"] + 1

    def _size_of(self, filename):
        try:
            return os.path.getsize(os.path.join(self._dir, filename))
        except OSError:
            return 0

    # ── resume detection ─────────────────────────────────────────────────────
    def _load_resume(self):
        try:
            with open(self.manifest, "r", encoding="utf-8") as fh:
                m = json.load(fh)
            # Check both directions. A current SDR identity has no ``hdr``
            # key, but an older HDR manifest does; ignoring extra manifest
            # keys would otherwise resume HDR segments through an SDR writer.
            if ("hdr" in m) != ("hdr" in self._identity):
                return [], 0
            for key, want in self._identity.items():
                have = m.get(key)
                if key == "fps":
                    if abs(float(have or 0) - want) > 0.01:
                        return [], 0
                elif have != want:
                    return [], 0
            from roop.journal import verify_and_recover_segments
            raw_segments, raw_done = _segments_that_exist(m, self._dir)
            segments, done, discarded = verify_and_recover_segments(
                self._dir, raw_segments, fps=self.fps, discard_truncated_tail=True
            )
            if discarded:
                bar_write(f"[Resume] verified segments with ffprobe: discarded {len(discarded)} truncated tail file(s)")
            stored_codec = str(m.get("effective_codec") or "").strip()
            self._effective_codec = stored_codec or (self.codec if segments else None)
            return segments, done
        except FileNotFoundError:
            # No manifest is the normal first-run state.  It is not a failed
            # resume and should not appear as a runtime fallback in the UI.
            return [], 0
        except Exception as _degrade_error:
            _swallowed("roop/segment_writer.py:226", _degrade_error, "fallback continued")
            return [], 0

    def record_stab_block(self, block: int) -> None:
        """Remember the stabiliser's block size, so a resume on another day's free RAM keeps the same look."""
        self.stab_block = int(block)
        self._write_manifest()

    def _write_manifest(self):
        try:
            m = dict(self._identity)
            if self.stab_block is not None:
                m["stab_block"] = self.stab_block
            m["effective_codec"] = self._effective_codec or ""
            m["segments"] = self.segments
            from project_checkpoint import _atomic_write
            _atomic_write(self.manifest, m)
        except Exception as e:
            bar_write(f"[Resume] could not write manifest: {e}")

    # ── writing ──────────────────────────────────────────────────────────────
    def _write_journal(self):
        try:
            import roop.globals as g
            from roop.journal import write_journal, build_journal_record
            job_id = str(getattr(g, "_active_project_id", "") or getattr(self, "signature", "") or "swap_job")
            record = build_journal_record(
                job_id=job_id,
                project_id=job_id,
                source_path=self._identity.get("source", ""),
                target_path=self.target_video,
                payload=self._identity,
                segments=self.segments,
                frame_start=self._identity.get("frame_start", 0),
                frame_end=self._identity.get("frame_end", 0),
                current_frame=self.total_encoded,
                status="IN_PROGRESS",
                seg_dir=self._dir,
            )
            write_journal(self._dir, record)
        except Exception as _journal_err:
            _swallowed("roop/segment_writer.py:_write_journal", _journal_err, "journal write fallback")

    def _default_chunk(self):
        """Choose a rotation interval from the detected source frame rate.

        Explicit ROOP_RESUME_CHUNK remains authoritative. Automatic mode uses a
        duration rather than a fixed frame count so 24/30/60 FPS clips get
        comparable crash-loss windows while avoiding needless encoder lifecycle
        work. The duration is configurable for finer-grained recovery.
        """
        try:
            seconds = float(os.environ.get("ROOP_RESUME_SEGMENT_SECONDS", "120"))
        except ValueError:
            seconds = 120.0
        return max(50, int(round(max(1.0, seconds) * max(1.0, self.fps))))

    def _open_next_segment(self):
        global _current
        self._hold_output()
        self._cur_seg_file = f"{self._seg_prefix}{self._seg_index:04d}{self._seg_ext}"
        path = os.path.join(self._dir, self._cur_seg_file)
        active_codec = self._effective_codec or self.codec
        from roop import hdr_pipeline
        hdr_spec = hdr_pipeline.active_for(self._identity["source"]) if self._identity["source"] else None
        if hdr_spec is not None:
            # The segment's first source frame: the trim start plus every frame
            # already committed (inherited parts included -- _next_first counts
            # them), so the writer's own master decode lines up with it.
            self._writer = hdr_pipeline.HdrVideoWriter(
                path, self.size[0], self.size[1], self.fps, hdr_spec,
                self._identity["source"],
                start_frame=self._identity["frame_start"] + self._next_first - 1,
                codec=active_codec, quality=self.crf,
                preset=self._writer_options.get("preset"))
        elif (hardware_stream_enabled() and
                active_codec in {"h264_nvenc", "hevc_nvenc", "av1_nvenc"}):
            self._writer = NVHardwareVideoWriter(
                path,
                self.size[0],
                self.size[1],
                self.fps,
                audio_source=None,
                codec=active_codec,
                crf=self.crf,
                **self._writer_options,
            )
            _video_io_hw.telemetry.register_encoder("encode", _video_io_hw.BACKEND_NVENC_PIPE)
        else:
            _video_io_hw.telemetry.register_encoder("encode", _video_io_hw.encoder_label(active_codec))
            self._writer = FFMPEG_VideoWriter(path, self.size, self.fps,
                                              codec=active_codec, crf=self.crf,
                                              audiofile=None,
                                              **self._writer_options)
        self._cur_frames = 0
        _current = {"index": len(self.segments) + 1, "file": self._cur_seg_file,
                    "first": self._next_first, "_written": 0, "bytes": 0,
                    "done": False, "inherited": False}

    def write_frame(self, img_array):
        if self._writer is None:
            self._open_next_segment()
        writer = self._writer
        writer.write_frame(img_array)
        actual_codec = str(getattr(writer, "codec", self.codec))
        if self._effective_codec is None:
            self._effective_codec = actual_codec
        elif actual_codec != self._effective_codec:
            try:
                writer.abort()
            finally:
                self._writer = None
                self._cur_seg_file = None
                self._cur_frames = 0
                global _current
                _current = None
            raise IOError(
                "segmented video encoder changed from "
                f"{self._effective_codec} to {actual_codec}; refusing to "
                "concat mixed-codec segments"
            )
        self._cur_frames += 1
        if _current is not None:
            _current["_written"] = self._cur_frames
        if self._cur_frames >= self.chunk or self.total_encoded in self.cuts:
            self._finalize_segment()

    def _finalize_segment(self):
        """Close the current segment (writes its trailer → playable) and commit
        it to the manifest. From this moment its frames survive a crash."""
        global _current
        if self._writer is None:
            return
        try:
            self._writer.close()
        except Exception:
            # The active file may contain a playable prefix, but it is not a
            # committed segment unless the encoder closed cleanly. Remove that
            # untrusted file and leave only the durable prefix in the manifest.
            failed_file = self._cur_seg_file
            self._writer = None
            _current = None
            self._cur_seg_file = None
            self._cur_frames = 0
            try:
                if failed_file:
                    os.remove(os.path.join(self._dir, failed_file))
            except OSError:
                pass
            raise
        self._writer = None
        _current = None
        # Committing is a claim that these frames survive a crash, so it has to be
        # true: check the encoder actually produced bytes. A dead encoder still
        # increments _cur_frames, and committing that is what puts an empty part
        # in the manifest for a later resume to trust.
        _seg_path = (os.path.join(self._dir, self._cur_seg_file)
                     if self._cur_seg_file else "")
        try:
            _seg_bytes = os.path.getsize(_seg_path) if _seg_path else 0
        except OSError:
            _seg_bytes = 0
        if self._cur_frames > 0 and _seg_bytes <= 0:
            bar_write(f"[Resume] part {len(self.segments) + 1} is EMPTY after "
                      f"{self._cur_frames} frames — the encoder produced no data, "
                      f"so it is discarded rather than committed. Resume still "
                      f"has parts 1-{len(self.segments)}.")
        if self._cur_frames > 0 and _seg_bytes > 0:
            digest = ""
            try:
                from project_checkpoint import file_sha256
                _sync(_seg_path)
                digest = file_sha256(_seg_path)
            except Exception as _degrade_error:
                _swallowed("roop/segment_writer.py:309", _degrade_error, "fallback continued")
                pass
            self.segments.append({"file": self._cur_seg_file, "frames": self._cur_frames,
                                  "start": self._identity["frame_start"] + self._next_first - 1,
                                  "bytes": _seg_bytes, "sha256": digest})
            self._seg_index += 1
            self._register(len(self.segments), self._cur_seg_file, self._cur_frames,
                           done=True)
            last = _parts[-1]
            # One line per part, so the console says what is safe on disk. This is
            # the only crash-survival signal a long run gives while it is running.
            bar_write(f"[Resume] ✓ part {last['index']} written · frames "
                  f"{last['first']}-{last['last']} · {last['bytes'] / 1048576:.0f} MB")
            self._write_manifest()
            self._write_journal()
            self._notify_checkpoint()
            gc.collect()
        else:
            try:
                os.remove(os.path.join(self._dir, self._cur_seg_file))
            except OSError:
                pass
        self._cur_seg_file = None
        self._cur_frames = 0

    @property
    def total_encoded(self) -> int:
        """Frames handed to the encoder so far: the committed segments PLUS the open one. The open segment is only
        committed by ``close()``, but ``procmgr_batch`` asserts frame-count parity BEFORE it closes the writer, so
        counting committed segments alone read 0 for any render shorter than one segment (and short by the open
        segment's frames for a longer one) - every such render failed the Stage 3 parity assertion at HEAD 04b432e."""
        return sum(int(s.get("frames", 0) or 0) for s in self.segments) + int(self._cur_frames or 0)

    # ── finish ───────────────────────────────────────────────────────────────
    def close(self):
        try:
            self._close()
        finally:
            self._release_output()

    def _close(self):
        global _active_writer
        _active_writer = None
        finalize_error = None
        with self._write_lock:
            try:
                self._finalize_segment()
            except Exception as e:
                finalize_error = e
                bar_write(f"[Resume] finalizing last segment failed: {e}")
        # Do not concatenate or clean up previously committed parts after the
        # active encoder failed. Doing so turns a late ffmpeg exit into a
        # truncated "successful" temp video and destroys the only resumable
        # prefix. The caller must see the failure, while the committed manifest
        # remains available for a later retry.
        if finalize_error is not None:
            raise finalize_error
        if not self.segments:
            return
        self._hold_output()
        # Completed run (nothing signalled a stop) → concat, then clean up.
        # Aborted run → concat too, so the partial video is playable, and clean up
        # as well: a deliberate Stop is a request for "give me what you rendered as
        # one file", and leaving the numbered parts behind made the output folder
        # look like the merge never happened. Set ROOP_RESUME_KEEP=1 to keep the
        # parts + manifest after a Stop so the run can be resumed later instead.
        # A hard crash never reaches this code at all, so crash-resume is unaffected.
        completed = bool(roop.globals.processing)
        if completed:
            fs = int(self._identity.get("frame_start", 0) or 0)
            fe = int(self._identity.get("frame_end", 0) or 0)
            if fe > fs:
                expected_trim_frames = fe - fs
                assert self.total_encoded == expected_trim_frames, (
                    f"SegmentedVideoWriter frame-count parity failure: "
                    f"encoded {self.total_encoded} frames, expected {expected_trim_frames} frames "
                    f"for trim range [{fs}, {fe})"
                )
        keep_after_stop = os.environ.get("ROOP_RESUME_KEEP", "0") == "1"
        preserve_parts = not completed and keep_after_stop
        # A single segment is already a complete MP4. Promote it directly to
        # avoid a second ffmpeg process and stream-copy pass on short clips;
        # retain concat for multi-part files and ROOP_RESUME_KEEP=1.
        promote = len(self.segments) == 1 and not preserve_parts
        if not promote:
            self._require_concat_space()
        ok = self._promote_single() if promote else self._concat()
        if not ok:
            # A failed merge used to fall through: close() returned normally,
            # the render logged "Done", and downstream picked up a truncated
            # temp video (2026-09-27: 1.23 of 3.15 GB, drive full). The parts
            # and the manifest are still on disk, so raising here loses
            # nothing -- a re-run with the same settings resumes straight to
            # this merge.
            try:
                os.remove(self.target_video)
            except OSError:
                pass
            raise IOError(
                f"could not merge {len(self.segments)} rendered part(s) into "
                f"{os.path.basename(self.target_video)}; the parts and "
                f"{os.path.basename(self.manifest)} are kept "
                f"in {self._dir} -- run again with the same settings to finish "
                f"the merge without re-rendering")
        if not completed and ok:
            n = len(self.segments)
            if keep_after_stop:
                bar_write(f"[Resume] stopped — merged {n} segment(s) into "
                      f"{os.path.basename(self.target_video)}; parts kept for resuming "
                      f"(ROOP_RESUME_KEEP=1).")
            else:
                bar_write(f"[Resume] stopped — merged {n} segment(s) into "
                      f"{os.path.basename(self.target_video)} and removed the parts "
                      f"(set ROOP_RESUME_KEEP=1 to keep them for resuming).")
        if ok and (completed or not keep_after_stop):
            self.cleanup(keep_merged=completed)

    def _require_concat_space(self):
        """Refuse the merge up front when the output drive cannot hold it.

        The stream-copy concat writes a second full copy of every part before
        cleanup() deletes them, so it needs the parts' total size free on the
        output drive. Running out part-way used to leave a truncated temp video
        and an ENOSPC traceback from whatever wrote next (the project
        checkpoint), which named neither the drive nor the shortfall.
        """
        need = 0
        for s in self.segments:
            size = self._size_of(s["file"]) or int(s.get("bytes", 0) or 0)
            need += size
        # Headroom for the container rewrite (+faststart) and the checkpoint
        # and log writes that follow.
        need += max(64 * 1048576, need // 100)
        try:
            free = shutil.disk_usage(os.path.abspath(self._dir)).free
        except OSError:
            return          # cannot measure -> let the merge itself decide
        if free < need:
            drive = os.path.splitdrive(os.path.abspath(self._dir))[0] or self._dir
            raise OSError(
                errno.ENOSPC,
                f"not enough space on {drive} to merge {len(self.segments)} "
                f"rendered part(s): need {need / 1073741824:.2f} GB free, have "
                f"{free / 1073741824:.2f} GB. The parts and "
                f"{os.path.basename(self.manifest)} are kept "
                f"in {self._dir}; free space and run again with the same "
                f"settings to finish the merge without re-rendering")

    def _promote_single(self) -> bool:
        try:
            source = os.path.join(self._dir, self.segments[0]["file"])
            if self.segments[0]["file"] != os.path.basename(self.target_video):     # else merged before a crash
                os.replace(source, self.target_video)
            return True
        except Exception as e:
            bar_write(f"[Resume] single-segment finalize failed: {e}")
            return False

    def _concat(self) -> bool:
        list_path = os.path.join(self._dir, f"{self._seg_prefix}list.txt")
        merged = os.path.join(self._dir, f"{self._seg_prefix}merge{self._seg_ext}")
        try:
            with open(list_path, "w", encoding="utf-8") as fh:
                for s in self.segments:
                    p = os.path.abspath(os.path.join(self._dir, s["file"])).replace("\\", "/")
                    fh.write("file '" + p.replace("'", "'\\''") + "'\n")
            cmd = [FFMPEG_BINARY, "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "concat", "-safe", "0", "-i", list_path,
                   "-c", "copy"]
            if self.target_video.lower().endswith((".mp4", ".mov", ".m4v")):
                cmd.extend(["-movflags", "+faststart"])
            cmd.append(merged)
            kwargs = {}
            if os.name == "nt":
                kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
            proc = subprocess.run(cmd, capture_output=True, **kwargs)
            if proc.returncode != 0:
                err = (proc.stderr or b"").decode("utf-8", "replace").strip()
                bar_write(f"[Resume] segment concat failed (ffmpeg exit {proc.returncode}): {err[:400]}")
                print(f"[Resume Error] segment concat failed (ffmpeg exit {proc.returncode}):\n{err}", flush=True)
                return False
            from roop.journal import frames_match, probe_segment_with_ffprobe
            playable, frames = probe_segment_with_ffprobe(merged, fps=self.fps)
            listed = sum(int(s["frames"]) for s in self.segments)
            if not playable or not frames_match(merged, frames, listed):
                bar_write(f"[Resume] the merged video has {frames} frame(s), its parts have {listed}; it is not used")
                return False
            _sync(merged)
            os.replace(merged, self.target_video)
            return True
        except Exception as e:
            bar_write(f"[Resume] segment concat failed: {e}")
            return False
        finally:
            for path in (list_path, merged):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def cleanup(self, keep_merged=False):
        """Remove the parts. A completed run first lists its merged video as the one finished part, so a crash
        before the final file is verified costs only that last step; `forget_merged` drops that list."""
        parts, name = self.segments, os.path.basename(self.target_video)
        self.segments = []
        if keep_merged:
            digest = str(parts[0].get("sha256") or "") if len(parts) == 1 else ""
            try:
                from project_checkpoint import file_sha256
                self.segments = [{"file": name, "frames": sum(int(s.get("frames", 0) or 0) for s in parts),
                                  "start": self._identity["frame_start"], "bytes": self._size_of(name),
                                  "sha256": digest or file_sha256(self.target_video)}]
                self._write_manifest()
            except OSError as exc:
                self.segments = []
                _swallowed("roop/segment_writer.py:cleanup", exc, "a crash from here on renders the clip again")
        for s in parts:
            if s["file"] != name:
                try:
                    os.remove(os.path.join(self._dir, s["file"]))
                except OSError:
                    pass
        if not self.segments:
            try:
                os.remove(self.manifest)
            except OSError:
                pass
        self._notify_checkpoint()

    def abort(self):
        """Stop after a processing failure without publishing a partial video.

        Finalized segments remain in the manifest for resume. Only the active
        segment is untrusted and is removed after its child encoder is closed.
        The caller retains the original processing exception, so cleanup errors
        are reported but never mask the failure that caused the abort.
        """
        global _current
        with self._write_lock:
            writer = self._writer
            failed_file = self._cur_seg_file
            self._writer = None
            self._cur_seg_file = None
            self._cur_frames = 0
            _current = None
            if writer is not None:
                try:
                    if hasattr(writer, "abort"):
                        writer.abort()
                    else:
                        writer.close()
                except Exception as exc:
                    bar_write(f"[Resume] aborted active segment after render failure: {exc}")
            try:
                if failed_file:
                    os.remove(os.path.join(self._dir, failed_file))
            except OSError:
                pass
            self._release_output()

    def flush_checkpoint(self):
        """Finalize only the current segment, keeping resumable parts intact.

        This is called after the pause boundary has drained pending output. The
        encoder process can therefore be closed before an application shutdown,
        while resume opens a fresh segment after the durable prefix.
        """
        with self._write_lock:
            had_writer = self._writer is not None
            self._finalize_segment()
            if not had_writer:
                self._write_manifest()
                self._notify_checkpoint()

    def _notify_checkpoint(self):
        callback = self._checkpoint_callback
        if callback is None:
            return
        try:
            callback(self)
        except Exception as exc:
            bar_write(f"[Resume] checkpoint callback failed: {exc}")
