"""Safe, bounded reading and extraction of faceset ZIP archives."""

import contextlib
import ntpath
import os
import shutil
import stat
import struct
import tempfile
import unicodedata
import zipfile
import zlib


_ZIP_MAX_ARCHIVE_BYTES = 512 * 1024 * 1024   # matches safe_paths' faceset upload cap
_ZIP_MAX_MEMBERS = 1024                      # V2 writer emits at most 33; leaves legacy headroom
_ZIP_MAX_MEMBER_BYTES = 64 * 1024 * 1024    # matches faceset_manager's per-reference cap
_ZIP_MAX_EXPANDED_BYTES = 2 * 1024 * 1024 * 1024  # 32 V2 references at the existing per-member cap
_ZIP_MAX_RATIO = 1000.0                      # bounded again by the byte caps above
_ZIP_MAX_CENTRAL_DIRECTORY_BYTES = 16 * 1024 * 1024
_ZIP_MAX_MEMBER_NAME_CHARS = 4096
_ZIP_MAX_PATH_DEPTH = 32
_ZIP_COPY_CHUNK_BYTES = 1024 * 1024
_ZIP_REPARSE_POINT = 0x0400
_ZIP_DOS_DEVICE = 0x0040
_ZIP_CODE_SUFFIXES = {
    ".bat", ".cmd", ".com", ".dll", ".dylib", ".exe", ".msi", ".pif",
    ".ps1", ".py", ".pyc", ".pyo", ".scr", ".sh", ".so", ".vbs",
    ".pkl", ".pickle",
}


def _zip_is_reparse(st):
    return (stat.S_ISLNK(st.st_mode)
            or bool(getattr(st, "st_file_attributes", 0) & _ZIP_REPARSE_POINT))


def _zip_check_path_components(path):
    """Refuse symlinks, junctions and non-directory parents in a filesystem path."""
    path = os.path.abspath(os.fspath(path))
    drive, tail = os.path.splitdrive(path)
    if os.name == "nt" and drive.startswith("\\\\"):
        raise ValueError("UNC archive paths are not supported")
    current = drive + os.sep if drive else os.sep
    for component in tail.strip(os.sep).split(os.sep):
        if not component:
            continue
        current = os.path.join(current, component)
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ValueError(f"cannot inspect archive path component: {current}") from exc
        if _zip_is_reparse(info):
            raise ValueError(f"archive path contains a symlink or junction: {current}")
        if current != path and not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"archive path parent is not a directory: {current}")
    return path


def _zip_eocd_limits(file_obj, file_size):
    """Bound central-directory parsing before ZipFile allocates its member table."""
    # The largest legal comment is 65535 bytes. Include room for ZIP64's locator
    # and fixed end record immediately before the classic EOCD.
    tail_size = min(file_size, 22 + 65535 + 20 + 56)
    file_obj.seek(file_size - tail_size)
    tail = file_obj.read(tail_size)
    eocd = b"PK\x05\x06"
    candidates = []
    cursor = len(tail)
    while True:
        cursor = tail.rfind(eocd, 0, cursor)
        if cursor < 0:
            break
        if cursor + 22 <= len(tail):
            comment_length = struct.unpack_from("<H", tail, cursor + 20)[0]
            if cursor + 22 + comment_length == len(tail):
                candidates.append(cursor)
        if cursor == 0:
            break
    if not candidates:
        raise ValueError("invalid or corrupt ZIP: end-of-directory record is missing or has trailing data")

    pos = candidates[0]
    (signature, disk_number, directory_disk, entries_on_disk, entry_count,
     directory_size, directory_offset, _comment_length) = struct.unpack_from(
         "<4s4H2LH", tail, pos)
    if signature != eocd or disk_number != 0 or directory_disk != 0:
        raise ValueError("multi-disk ZIP archives are not supported")
    eocd_absolute = file_size - tail_size + pos

    zip64_required = (entries_on_disk == 0xFFFF or entry_count == 0xFFFF
                      or directory_size == 0xFFFFFFFF or directory_offset == 0xFFFFFFFF)
    if zip64_required:
        locator_absolute = eocd_absolute - 20
        if locator_absolute < 0:
            raise ValueError("invalid ZIP64 locator")
        file_obj.seek(locator_absolute)
        locator = file_obj.read(20)
        if len(locator) != 20:
            raise ValueError("truncated ZIP64 locator")
        locator_sig, locator_disk, zip64_offset, disk_count = struct.unpack("<4sIQI", locator)
        if locator_sig != b"PK\x06\x07" or locator_disk != 0 or disk_count != 1:
            raise ValueError("multi-disk or invalid ZIP64 archive")
        if zip64_offset < 0 or zip64_offset + 56 > locator_absolute:
            raise ValueError("invalid ZIP64 end record")
        file_obj.seek(zip64_offset)
        record = file_obj.read(56)
        if len(record) != 56:
            raise ValueError("truncated ZIP64 end record")
        (record_sig, record_size, _made, _needed, zip64_disk, zip64_directory_disk,
         entries_on_disk, entry_count, directory_size, directory_offset) = struct.unpack(
             "<4sQ2H2I4Q", record)
        if (record_sig != b"PK\x06\x06" or record_size < 44
                or zip64_disk != 0 or zip64_directory_disk != 0
                or record_size > locator_absolute - zip64_offset - 12):
            raise ValueError("invalid ZIP64 end record")

    cd_limit = zip64_offset if zip64_required else eocd_absolute
    if entries_on_disk != entry_count:
        raise ValueError("multi-disk ZIP archives are not supported")
    if entry_count > _ZIP_MAX_MEMBERS:
        raise ValueError(f"ZIP has too many members ({entry_count} > {_ZIP_MAX_MEMBERS})")
    if directory_size > _ZIP_MAX_CENTRAL_DIRECTORY_BYTES:
        raise ValueError("ZIP central directory exceeds the size limit")
    if directory_offset < 0 or directory_size < 0 or directory_offset > cd_limit or directory_size > cd_limit - directory_offset:
        raise ValueError("ZIP central directory is outside the archive")
    return entry_count


def _zip_member_path(info):
    """Return (portable relative parts, is_directory, normalized key)."""
    name = getattr(info, "orig_filename", info.filename)
    if (not isinstance(name, str) or not name
            or any(ord(c) < 0x20 or ord(c) == 0x7F for c in name)
            or len(name) > _ZIP_MAX_MEMBER_NAME_CHARS or "\\" in name):
        raise ValueError("ZIP member has an invalid or ambiguous name")
    if name.startswith("/") or ntpath.splitdrive(name)[0]:
        raise ValueError(f"ZIP member uses an absolute or drive-qualified path: {name!r}")

    trailing_separator = name.endswith("/")
    raw_parts = name[:-1].split("/") if trailing_separator else name.split("/")
    if (not raw_parts or len(raw_parts) > _ZIP_MAX_PATH_DEPTH
            or any(part in ("", ".", "..") for part in raw_parts)):
        raise ValueError(f"ZIP member has an unsafe path: {name!r}")
    for part in raw_parts:
        if (":" in part or part.endswith((".", " ")) or any(c in part for c in '<>"|?*')
                or len(part.encode("utf-16-le", errors="surrogatepass")) // 2 > 255):
            raise ValueError(f"ZIP member has a non-portable path component: {name!r}")
        base = part.split(".", 1)[0].rstrip(" .").casefold()
        if (base in {"con", "prn", "aux", "nul"}
                or base in {f"com{i}" for i in "123456789¹²³"}
                or base in {f"lpt{i}" for i in "123456789¹²³"}):
            raise ValueError(f"ZIP member uses a reserved device name: {name!r}")

    mode = (info.external_attr >> 16) & 0xFFFF
    mode_type = stat.S_IFMT(mode)
    dos_attributes = info.external_attr & 0xFFFF
    if dos_attributes & (_ZIP_REPARSE_POINT | _ZIP_DOS_DEVICE):
        raise ValueError(f"ZIP member is a reparse point or device: {name!r}")
    if mode_type not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise ValueError(f"ZIP member is a symlink or special file: {name!r}")
    declared_directory = mode_type == stat.S_IFDIR or bool(dos_attributes & 0x10)
    if trailing_separator and mode_type == stat.S_IFREG:
        raise ValueError(f"ZIP member directory marker is inconsistent: {name!r}")
    if not trailing_separator and declared_directory:
        raise ValueError(f"ZIP member directory marker is inconsistent: {name!r}")
    is_directory = trailing_separator or declared_directory
    if is_directory and info.file_size:
        raise ValueError(f"ZIP directory member contains data: {name!r}")
    if not is_directory and os.path.splitext(raw_parts[-1])[1].casefold() in _ZIP_CODE_SUFFIXES:
        raise ValueError(f"ZIP member contains executable or pickle content: {name!r}")

    key_parts = [unicodedata.normalize("NFC", part).casefold() for part in raw_parts]
    return tuple(raw_parts), is_directory, "/".join(key_parts)


def _zip_preflight(zip_file, declared_count, *, allow_extensions=None):
    infos = zip_file.infolist()
    if len(infos) != declared_count or len(infos) > _ZIP_MAX_MEMBERS:
        raise ValueError("ZIP member count does not match its directory record or exceeds the limit")
    if not infos:
        raise ValueError("ZIP archive has no members")

    allowed_exts = None
    if allow_extensions is not None:
        allowed_exts = {
            ext.casefold() if ext.startswith(".") else f".{ext.casefold()}"
            for ext in allow_extensions
        }

    parsed = []
    seen = {}
    expanded_total = 0
    compressed_total = 0
    for info in infos:
        parts, is_directory, key = _zip_member_path(info)
        if not is_directory and allowed_exts is not None:
            ext = os.path.splitext(parts[-1])[1].casefold()
            if ext not in allowed_exts:
                raise ValueError(f"ZIP member extension is not allowed: {info.filename!r}")
        if key in seen:
            raise ValueError(f"ZIP contains duplicate or case-ambiguous member: {info.filename!r}")
        for depth in range(1, len(parts)):
            parent_key = "/".join(unicodedata.normalize("NFC", p).casefold()
                                   for p in parts[:depth])
            if seen.get(parent_key) == "file":
                raise ValueError(f"ZIP member is nested under a file: {info.filename!r}")
        if not is_directory and any(existing.startswith(key + "/") for existing in seen):
            raise ValueError(f"ZIP file conflicts with a nested member: {info.filename!r}")
        seen[key] = "directory" if is_directory else "file"

        if info.flag_bits & 0x1:
            raise ValueError(f"encrypted ZIP members are not supported: {info.filename!r}")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError(f"unsupported ZIP compression method: {info.filename!r}")
        if info.file_size < 0 or info.compress_size < 0:
            raise ValueError(f"ZIP member has invalid declared sizes: {info.filename!r}")
        if info.file_size > _ZIP_MAX_MEMBER_BYTES:
            raise ValueError(f"ZIP member exceeds the {_ZIP_MAX_MEMBER_BYTES}-byte limit: {info.filename!r}")
        if info.file_size:
            ratio = info.file_size / max(info.compress_size, 1)
            if ratio > _ZIP_MAX_RATIO:
                raise ValueError(f"ZIP member exceeds the {_ZIP_MAX_RATIO:g}:1 compression-ratio limit: {info.filename!r}")
        expanded_total += info.file_size
        compressed_total += info.compress_size
        if expanded_total > _ZIP_MAX_EXPANDED_BYTES:
            raise ValueError("ZIP expanded contents exceed the total size limit")
        if compressed_total > _ZIP_MAX_ARCHIVE_BYTES:
            raise ValueError("ZIP compressed members exceed the archive size limit")
        parsed.append((info, parts, is_directory))

    return parsed, expanded_total


def _zip_check_target(target, entries):
    target = _zip_check_path_components(target)
    if os.path.lexists(target):
        info = os.lstat(target)
        if _zip_is_reparse(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("ZIP extraction target must be a regular directory, not a link or file")
    for _info, parts, is_directory in entries:
        current = target
        for index, part in enumerate(parts):
            current = os.path.join(current, part)
            if not os.path.lexists(current):
                continue
            item = os.lstat(current)
            if _zip_is_reparse(item):
                raise ValueError(f"ZIP extraction would traverse a symlink or junction: {current}")
            last = index == len(parts) - 1
            should_be_dir = (not last) or is_directory
            if should_be_dir and not stat.S_ISDIR(item.st_mode):
                raise ValueError(f"ZIP extraction path conflicts with a file: {current}")
            if not should_be_dir and not stat.S_ISREG(item.st_mode):
                raise ValueError(f"ZIP extraction target is not a regular file: {current}")
    return target


def _zip_publish(stage, target, entries):
    """Publish verified staged members atomically per file and roll back on errors."""
    directories = set()
    files = []
    for _info, parts, is_directory in entries:
        if is_directory:
            directories.add(parts)
        else:
            files.append(parts)
        for depth in range(1, len(parts)):
            directories.add(parts[:depth])
    directories = sorted(directories, key=lambda parts: (len(parts), parts))
    created_dirs = []
    published = []
    backup_root = None
    rollback_ok = True
    failed = False
    try:
        for parts in directories:
            directory = os.path.join(target, *parts)
            _zip_check_path_components(os.path.dirname(directory))
            if not os.path.lexists(directory):
                os.mkdir(directory)
                created_dirs.append(directory)
            info = os.lstat(directory)
            if _zip_is_reparse(info) or not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"ZIP extraction directory is unsafe: {directory}")

        for parts in files:
            source = os.path.join(stage, *parts)
            destination = os.path.join(target, *parts)
            _zip_check_path_components(os.path.dirname(destination))
            previous = None
            if os.path.lexists(destination):
                info = os.lstat(destination)
                if _zip_is_reparse(info) or not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"ZIP extraction destination is unsafe: {destination}")
                if backup_root is None:
                    backup_root = tempfile.mkdtemp(prefix=".faceset-unzip-backup-", dir=os.path.dirname(target))
                previous = os.path.join(backup_root, *parts)
                os.makedirs(os.path.dirname(previous), exist_ok=True)
                # COPY, then let os.replace(source, destination) swap atomically: a crash can never leave the
                # destination missing (moving it first left a window with no file at all).
                shutil.copy2(destination, previous)
            try:
                os.replace(source, destination)
            except Exception:
                if previous is not None:
                    try:
                        os.replace(previous, destination)
                    except OSError as rollback_exc:
                        rollback_ok = False
                        raise RuntimeError(
                            f"ZIP publish failed; previous file recovery copy remains at {previous}"
                        ) from rollback_exc
                raise
            published.append((destination, previous))
    except Exception as exc:
        failed = True
        for destination, previous in reversed(published):
            try:
                if os.path.lexists(destination):
                    os.remove(destination)
                if previous is not None and os.path.lexists(previous):
                    os.replace(previous, destination)
            except OSError:
                rollback_ok = False
        for directory in reversed(created_dirs):
            try:
                os.rmdir(directory)
            except OSError:
                if os.path.lexists(directory):
                    rollback_ok = False
        if not rollback_ok:
            raise RuntimeError(
                f"ZIP publish failed; recovery files were preserved at {backup_root}"
            ) from exc
        raise
    finally:
        # Keep a recovery copy if rollback could not restore an overwritten file.
        if backup_root is not None and (not failed or rollback_ok):
            shutil.rmtree(backup_root, ignore_errors=True)


@contextlib.contextmanager
def _open_validated_zip(path, *, allow_extensions=None):
    """Open and preflight-validate a regular ZIP archive without following links."""
    archive_path = _zip_check_path_components(path)
    source_stat = os.lstat(archive_path)
    if _zip_is_reparse(source_stat) or not stat.S_ISREG(source_stat.st_mode):
        raise ValueError("ZIP source must be a regular file, not a symlink or junction")

    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    archive_fd = os.open(archive_path, open_flags)
    with os.fdopen(archive_fd, "rb") as archive_handle:
        opened_stat = os.fstat(archive_handle.fileno())
        path_stat = os.lstat(archive_path)
        if (_zip_is_reparse(opened_stat) or not stat.S_ISREG(opened_stat.st_mode)
                or (opened_stat.st_dev, opened_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino)):
            raise ValueError("ZIP source changed or resolved through a link while opening")
        if opened_stat.st_size > _ZIP_MAX_ARCHIVE_BYTES:
            raise ValueError(f"ZIP archive exceeds the {_ZIP_MAX_ARCHIVE_BYTES}-byte limit")
        declared_count = _zip_eocd_limits(archive_handle, opened_stat.st_size)
        archive_handle.seek(0)
        try:
            with zipfile.ZipFile(archive_handle, "r") as zip_file:
                entries, expanded_total = _zip_preflight(
                    zip_file, declared_count, allow_extensions=allow_extensions
                )
                yield zip_file, entries, expanded_total
        except (zlib.error, EOFError, NotImplementedError, RecursionError) as exc:
            raise ValueError("ZIP is corrupt, uses an unsupported feature or is nested too deeply") from exc


@contextlib.contextmanager
def open_validated_zip(path, *, allow_extensions=None):
    """Context manager yielding a preflight-validated ``zipfile.ZipFile``."""
    with _open_validated_zip(path, allow_extensions=allow_extensions) as (zip_file, _entries, _total):
        yield zip_file


def read_member_bounded(zf, info, *, max_bytes=None):
    """Read one ZIP member under strict byte, ratio, and declared-size bounds."""
    limit = _ZIP_MAX_MEMBER_BYTES if max_bytes is None else int(max_bytes)
    if limit < 0:
        raise ValueError("max_bytes must be non-negative")
    if isinstance(info, str):
        info = zf.getinfo(info)
    if info.file_size < 0 or info.compress_size < 0:
        raise ValueError(f"ZIP member has invalid declared sizes: {info.filename!r}")
    if info.file_size > limit:
        raise ValueError(f"ZIP member exceeds the {limit}-byte limit: {info.filename!r}")
    if info.file_size and info.file_size / max(info.compress_size, 1) > _ZIP_MAX_RATIO:
        raise ValueError(f"ZIP member exceeds the {_ZIP_MAX_RATIO:g}:1 compression-ratio limit: {info.filename!r}")
    chunks = []
    actual = 0
    with zf.open(info, "r") as member:
        while True:
            chunk = member.read(_ZIP_COPY_CHUNK_BYTES)
            if not chunk:
                break
            actual += len(chunk)
            if actual > limit:
                raise ValueError(f"ZIP member exceeds the {limit}-byte limit: {info.filename!r}")
            if actual / max(info.compress_size, 1) > _ZIP_MAX_RATIO:
                raise ValueError(f"ZIP member exceeds the {_ZIP_MAX_RATIO:g}:1 compression-ratio limit: {info.filename!r}")
            chunks.append(chunk)
    if actual != info.file_size:
        raise ValueError(f"ZIP member size did not match its directory record: {info.filename!r}")
    return b"".join(chunks)


def unzip(zipfilename: str, target_path: str):
    """Safely extract a faceset ZIP after bounded validation and CRC checking.

    The app's current V2 writer emits no more than 32 reference PNGs plus its
    manifest. These generous caps retain room for older V1 libraries while
    bounding work: compressed bytes match the upload contract, individual
    images match the existing 64 MiB reader limit, and total expansion allows
    32 such images. Contents are staged and CRC-checked before any target file
    is replaced; valid nested paths remain nested.
    """
    parent = os.path.dirname(os.path.abspath(os.fspath(target_path)))
    _zip_check_path_components(parent)
    if not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    _zip_check_path_components(parent)

    stage = None
    with _open_validated_zip(zipfilename) as (zip_file, entries, expanded_total):
        target = _zip_check_target(target_path, entries)
        available = shutil.disk_usage(parent).free
        if expanded_total > available:
            raise ValueError("not enough free space for the validated ZIP contents")
        stage = tempfile.mkdtemp(prefix=".faceset-unzip-stage-", dir=parent)
        _zip_check_path_components(stage)
        expanded_actual = 0
        try:
            for info, parts, is_directory in entries:
                staged_path = os.path.join(stage, *parts)
                if is_directory:
                    os.makedirs(staged_path, exist_ok=True)
                    # Empty directory records may still have a short deflate
                    # stream; consume it so zipfile verifies its CRC too.
                    with zip_file.open(info, "r") as member:
                        if member.read(1):
                            raise ValueError(f"ZIP directory member contains data: {info.filename!r}")
                    continue
                os.makedirs(os.path.dirname(staged_path), exist_ok=True)
                member_actual = 0
                with zip_file.open(info, "r") as member, open(staged_path, "xb") as output:
                    while True:
                        chunk = member.read(_ZIP_COPY_CHUNK_BYTES)
                        if not chunk:
                            break
                        member_actual += len(chunk)
                        expanded_actual += len(chunk)
                        if member_actual > _ZIP_MAX_MEMBER_BYTES:
                            raise ValueError(f"ZIP member exceeds the {_ZIP_MAX_MEMBER_BYTES}-byte limit: {info.filename!r}")
                        if expanded_actual > _ZIP_MAX_EXPANDED_BYTES:
                            raise ValueError("ZIP expanded contents exceed the total size limit")
                        if member_actual / max(info.compress_size, 1) > _ZIP_MAX_RATIO:
                            raise ValueError(f"ZIP member exceeds the {_ZIP_MAX_RATIO:g}:1 compression-ratio limit: {info.filename!r}")
                        output.write(chunk)
                if member_actual != info.file_size:
                    raise ValueError(f"ZIP member size did not match its directory record: {info.filename!r}")

            if expanded_actual != expanded_total:
                raise ValueError("ZIP expanded size did not match its directory records")
            # Recheck target and destination parents after staging, then publish.
            _zip_check_target(target, entries)
            if not os.path.lexists(target):
                os.replace(stage, target)
                stage = None
            else:
                _zip_publish(stage, target, entries)
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
