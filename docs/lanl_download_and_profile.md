# LANL Cyber1 — Windows download, ingestion and profile

Official source: https://csr.lanl.gov/data/cyber1/

## Files required

- `auth.txt.gz` (official page: approx. 7.2 GB)
- `redteam.txt.gz` (approx. 4.8 KB)

Do not use `lanl-auth-dataset-1.bz2`: that is a distinct LANL dataset with a 3-column format rather than this project's 9-column authentication events.

## Browser steps

1. Open the official Cyber1 page in a desktop browser.
2. Scroll to **Data**. Enter an email address and intended research use in the form provided.
3. Follow the on-page submission/download instructions; download `redteam.txt.gz`, then `auth.txt.gz`. Download controls may appear after completing the form. If the page does not allow download, use the site's published contact `cyberdata@lanl.gov` for access assistance; don't guess direct file URLs.
4. In Windows Downloads, verify extensions (`.gz` not `.gz.zip`, `.gz.txt`, or `.part`). Browser download may take a while for the large auth archive.
5. Move **both intact `.gz` archives** to `Code/data/external/lanl/`; do not decompress the 7.2 GB archive. The reader streams gzip.
6. Run `python -m identity_threat.external.verify_downloads --folder data/external/lanl` to check the beginning of each file, then run the Step 11 real adapter.

## PowerShell setup and preflight

From the Code directory:

```powershell
New-Item -ItemType Directory -Force -Path data/external/lanl
Get-ChildItem data/external/lanl | Select-Object Name,Length
python -m identity_threat.external.verify_downloads --folder data/external/lanl
```

**Limitations of preflight:** It checks only the beginning of the gzip streams, not full integrity, checksum, or completeness. No authenticated publisher-provided checksum has been established here.

## Real LANL pipeline

```powershell
python -m identity_threat.external.run_lanl --config configs/lanl_external.yaml
python -m identity_threat.external.profiling.run_profile --config configs/lanl_profile_real.yaml
code artifacts/external/lanl_profile/profile_summary.md
```

Your existing `lanl_external.yaml` reads up to **50,000 events** and scans up to **1,000,000 raw lines**, beginning at the start of the file. It does not download or search the full archive, and likely will not include known red-team matches in that initial sample. Zero matches in a sample is not zero compromises in the full log. Larger samples require careful resource planning.

For an *early development profile*, this bounded sample is appropriate to test schema and completeness. For *red-team event analysis*, we will later prepare explicit time-window selection with historical warmup and no leakage, rather than treating a convenience slice as a representative benchmark.

## Demo pipeline, before downloading

```powershell
python -m identity_threat.external.run_lanl --config configs/lanl_demo.yaml
python -m identity_threat.external.profiling.run_profile --config configs/lanl_profile_demo.yaml
python -m pytest -q
code artifacts/external/lanl_profile_demo/profile_summary.md
```

The 12-row fixture is fabricated for code testing. No detection metrics are valid.

## Methodological safeguards

- Authentication timestamps are seconds relative to an undisclosed epoch; do not assign calendar dates.
- `unverified` is **not benign**; do not compute precision, FPR or model PR-AUC from these unknown labels.
- LANL_AUTH_V1 features do not match the synthetic v1 model schema; never pass real LANL data to the old synthetic model.
- This is a population and label-key coverage diagnostic, not a trained detector or independent evaluation.
- Keep the archives out of Git. Existing `.gitignore` patterns already exclude `data/external/` and `artifacts/`.
