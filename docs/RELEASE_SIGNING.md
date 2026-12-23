# Signing updates and releases

The updater installs a commit only when a key **you** trust signed it. Without a trust store,
Pinokio's Update refuses every time; this is on purpose.

## Let this PC take updates

1. Make a signature (the key file is created on first use; keep it off this repository and back it up):

   ```powershell
   app\env\Scripts\python.exe tools\release_manifest.py sign-update --commit <40-character commit> --key D:\keys\publisher.key
   ```

2. Put the printed `keys` and `release_signatures` into a JSON file outside the repository:

   ```json
   {"schema_version": 1,
    "allowed_origins": ["https://github.com/<owner>/roop-ultimate"],
    "keys": [],
    "release_signatures": []}
   ```

3. Set `ROOP_UPDATE_TRUSTED_KEYS` to that file's full path, then update.

One signature admits one commit. Sign only a commit you have checked.

## Record a release

```powershell
app\env\Scripts\python.exe tools\release_manifest.py build --out ..\release-record
app\env\Scripts\python.exe tools\release_manifest.py sign --release ..\release-record --key D:\keys\publisher.key
app\env\Scripts\python.exe tools\release_manifest.py verify --release ..\release-record --trust D:\keys\trusted.json
```

`build` writes the manifest (every committed file's SHA-256, contract versions, tool versions),
a software SBOM and a separate model BOM. Run it with the app's Python so the installed packages
are listed. `verify` prints `SAFE`, `UNVERIFIED` (the signer cannot be established) or
`MISMATCH` (something differs), and exits 0 only for `SAFE`. It checks the checkout and the
SBOMs, not the installed packages or model files. The updater does not read this record.

## Rotate or revoke a key

Add the new key to `keys`, then add `"revoked": true` to the old entry. Signatures from a
revoked key are refused. Losing the key file means signing with a new key and updating each
trust store by hand.
