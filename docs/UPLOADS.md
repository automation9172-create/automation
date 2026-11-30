# Daily uploads are paused

The workflow `.github/workflows/generate-and-upload.yml` has no `schedule:` block, and `PRODUCTION_START_DATE` defaults to
2099-01-01, so nothing runs by itself. A manual run (Actions > Run workflow) still works; choose `private` for tests.

## Turning daily uploads on (only when the owner says so)

1. Choose how many videos a day (1-6). Slot i belongs to repository i mod 3 (see `fleet.json` and `phonics_engine/failover.py`);
   the slot times are in `SLOT_TIMES`.
2. Add a `schedule:` block under `on:` with the cron lines printed by `python -m phonics_engine.failover crons`
   (each with `timezone: "Asia/Kolkata"`), restricted to the slots you want.
3. Set the repository variable `PRODUCTION_START_DATE` to the first day (India date, `YYYY-MM-DD`).
4. Make sure each repository has the secrets `PIXABAY_API_KEY`, `PEXELS_API_KEY`, `YOUTUBE_TOKEN_JSON` and `PEER_TOKENS`.
