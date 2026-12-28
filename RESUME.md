# Curanex release handoff

**Resume at step 1 under Next steps.** Web QA and local export are complete. Public deployment is pending the owner's new Git version and a hosted API. No public deployment or push has been made during this QA pass.

## Checkout and scope

Use the Downloads checkout containing commit `cd2b2e7` on `master`. It contains the 12 earlier local commits plus QA fixes. The Desktop curanex-pro folder has separate work. The clean GitHub clone lacks those local commits. Preserve the existing unstaged .gitignore and untracked launch and training files. This handoff is committed separately after the fixes.

The owner wants web first, always available with the PC off, and will provide the Git link/version before a deployment attempt. Use browser sign-in. Keep secrets out of chat, Git, the browser bundle and this file.

## Completed

- [x] Compared GitHub and Claude's checkout. Confirmed Gym Coach and the screening registry changes.
- [x] Fixed fabricated offline predictions, failing uploads returning a sample ID, mobile onboarding overflow, a stroke idiom false alert, watch help routing, and blocking search warm-up. Screening explanations use a fixed template and avoid interpreting scores as personal odds.
- [x] Guarded arm and knee screening with an image type check. A mismatched or unrecognized scan asks for a new upload. The configured vision service processes these images. A blue test image was rejected. Matching anatomy was mocked in regression tests.
- [x] Backend pytest suite passed 174 tests. After the last timeout and wording edits, 35 focused tests passed. TypeScript passed. The separate red-flag suite escalated 59/59 prompts on the baseline.
- [x] Tested two synthetic accounts, access restrictions, logout, watch updates and record separation. A bad file returned 415. A real JPEG upload succeeded.
- [x] Built Expo web with an explicit test API URL. Ran 17 Chrome navigation checks including onboarding, demo profile, desktop and mobile layouts and AI Doctor connected to the local API. No uncaught JS exceptions recorded. These were page checks, not full interactions with every feature.
- [x] Added vercel.json and .vercelignore. Fresh temp folder with committed web files, Node 22, npm ci --ignore-scripts, then npm run export:web produced 64 files in dist. This was a local build with a placeholder URL. No Vercel cloud build has run.

## Prediction and response evidence

Local fixtures and synthetic inputs only. Model scores are screening outputs. The following small worker samples do not establish clinical accuracy or generalization.

| Check | Observed result |
| --- | --- |
| Malaria cell images | 17/20 parasitized and 20/20 uninfected correct. 37/40 overall. Median worker request about 0.12 s. |
| MURA elbow X-rays | 17/20 positive and 15/20 negative correct. 32/40 overall. Median worker request about 0.23 s. |
| Diabetes survey | Higher-risk and lower-risk profiles separated. Negative age rejected. |
| Heart strain | Synthetic higher and lower profiles separated. Incomplete form prompted for more fields. |
| Chat | Diabetes symptoms prompted a screening form. The provider responded to a synthetic request. First cold chat originally took 67.4 s. Search now skips embedding retrieval during warm-up. Recheck cold and warm times on the hosted server. |

The image batches used 20 samples per label with random seed 112, resizing to at most 1100 pixels and JPEG quality 95. Worker times exclude upload, image identification, chat and network latency. Two chest films originally got inappropriate arm scores. The new guard reduces that risk but depends on the vision provider. Verify matching and mismatched X-rays end to end before release. Never count wrong-body inputs as valid model evaluations.

## Next steps

1. [ ] Get the new Git URL and branch or SHA from the owner. Run git status -sb, git log -3 --oneline and git branch -a --contains cd2b2e7. Confirm the version includes the QA commit and this file. Reconcile changes before publishing. Do not overwrite the owner's local changes.
2. [ ] Locate or provision the always-on API and workers. Check Docker Compose settings, persistent records and upload storage, encryption configuration, private worker networking, allowed origins, and the model files. Restore and test cloud storage. Local logs showed cloud read and upload connection errors. Verify save, restart, reload, logout and cross-account isolation with synthetic data.
3. [ ] Use Vercel at the repository root with framework Other, build command npm run export:web and output dist. Set EXPO_PUBLIC_API_URL to the public HTTPS FastAPI base URL without a trailing slash, or supply an actual same-origin /api proxy. No proxy is created by the SPA rewrite. Configure the API to accept the website origin. Redeploy after changing public build variables. Never put private API keys into EXPO_PUBLIC variables.
4. [ ] Run the release checks below and create a Vercel preview once the owner supplies the Git version. Test deep links, asset responses, API health JSON, auth, a watch sync, a tabular check, image routing, chat, and a backend outage. Confirm that an unavailable server shows no prediction. Check the production domain with the development PC offline before marking deployment complete.
5. [ ] Remaining QA includes all 50 live model integrations, voice, camera, device integrations, doctor approval and sharing, recovery after restart, concurrency, latency under load, and clinical review of missed cases. Review remaining repository lint warnings, including XML upload parsing. Keep real patient data out of previews.

## Reproduce locally

From the repo root with dependencies installed, in PowerShell:

```powershell
npm ci
npm run typecheck
npm run export:web
Set-Location backend
.venv/Scripts/python.exe -m pytest -q tests
.venv/Scripts/python.exe tools/verify_e2e.py safety
```

Use the backend's configured Python environment on another machine. The local machine already had model artifacts and cached embeddings. Set up separate test storage and synthetic accounts before running integration checks. Never use production credentials for test records. Update these checkboxes and the tested commit after each release step.
