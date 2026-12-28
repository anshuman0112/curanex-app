# Curanex release handoff

**Next action: resume the Vercel + Supabase migration below.** User requested deployment to the anshuman01 workspace. Never ask for the six-digit code in chat. Check project status before retrying. The GitHub branch is master in curanex-app.git. Storage changes 4b5f033, model changes 14c1d8a. Check git log and git status before continuing. Leave the user's .gitignore, launch settings and untracked Kaggle outputs alone.

## Vercel-only delivery branch

- [x] Pushed vercel-release with Vercel Services for Expo, FastAPI and three private model workers. The preview is protected by Vercel Authentication. Production remains on master at https://curanex-app.vercel.app.
- [x] Created a restricted Supabase database login and verified the transaction pooler with SSL certificate and hostname verification. Configured branch-scoped Vercel variables and a separate private staging bucket. No existing health data was copied.
- [x] Added account-owned session uploads backed by private storage and the Postgres retry queue. Five focused cloud and screening tests passed locally.
- [ ] Check the new Vercel build and test signed-in chat, tabular screening, image screening, watch sync, account separation and retrieval after a cold start. Do not promote the branch until the active model artifacts and hosted checks are complete.
- [x] Vercel built and deployed all four containers in the initial preview. The first HTTP health check failed with a missing knowledge package. Included the package in the next image and committed private model artifact retrieval with checksum validation.
- [x] Fixed the missing knowledge package and pushed commit 0d8d796. All five model files are in the private curanex-vercel-models bucket. Verified authenticated reads. The worker verifies size and SHA-256 before using each downloaded file.
- [x] Ran the local regression suite on the Vercel worktree. 181 passed, one skipped. The mounted /api/health endpoint returned HTTP 200 locally.
- [ ] The published preview at https://curanex-28402fzt1-anshuman01.vercel.app failed live health with HTTP 500 because the container listened on 8000 and Vercel expected 80. Verify the subsequent branch build after the Docker CMD fix. The buffered smoke test is in %TEMP%\curanex-vercel-tools\live_smoke.py. It uses synthetic accounts and public benchmark images. Check health, auth, watch sync, account isolation and both image models. Inspect runtime logs on any 5xx.
- [x] Vercel commit ddcea56 is Ready at https://curanex-37mbuvn87-anshuman01.vercel.app. Verified hosted /api/health HTTP 200, synthetic signup and session read-back, watch sync with account separation, and two distinct real diabetes model responses (Lower risk and Higher risk).
- [x] Verified a known parasitized benchmark cell through the hosted upload and malaria screening routes. The result flagged parasite signs.
- [ ] Image account-isolation follow-up returned HTTP 503. The elbow X-ray and watch read-back after idle are pending. The owner paused testing and requested the current Vercel link and GitHub push.
- [ ] Verify production readiness and configure production-only credentials and storage before moving the public domain. Browser preview authentication is enabled. The CLI created an automation bypass for testing, which can be removed after the tests. No hosted full release has been verified.

## Vercel + Supabase migration

The owner selected the full-app migration with no new paid service or card. Oracle signup stopped at card verification. Keep the live frontend in demo mode until a real end-to-end staging test passes.

- [x] Added a transaction-pooler-compatible Postgres path for existing accounts, sessions, case sharing, doctor roles and encrypted cloud retry records. SQLite remains available for local development. Hosted signup reserves the admin email and does not auto-grant the admin role.
- [x] Applied backend/supabase/accounts.sql to the connected Curanex project in the Supabase SQL Editor and verified eight tables in curanex_private. No account or patient records were copied. Database credentials stay out of Git and chat.
- [ ] Provision a restricted database login with access only to curanex_private, configure its SSL pooler DSN as CURANEX_POSTGRES_DSN in staged server-side settings, and verify the hosted connection. Import the original numeric account IDs and keep the matching RECORDS_KEY before enabling any existing bucket. Use an isolated bucket for synthetic staging.
- [ ] Move session image bytes out of local disk, preserve ownership on screening uploads, and arrange an execution mechanism for queued writes that survives serverless suspension. Validate the supported upload sizes and recoverability after instance recycling.
- [ ] Build and size separate private model worker images for Vercel. The existing local torch worker image is ~4.7 GB, and five active ONNX artifacts only exist locally. Verify plan limits and the full catalog before exposing the API. Configure worker connections privately and keep Supabase secrets server-side.
- [ ] In the staged deployment verify sign-in, account isolation, representative tabular and image screening, and synthetic watch sync with read-back after a cold start. Only then connect the production website. No live screening or cloud-sync test of the Vercel backend has run.

## Always-on backend deployment

- [x] Prepared and validated the production Compose config. Only Caddy publishes ports 80 and 443. API, Redis and workers remain private. Accounts, uploads and certificates use persistent volumes. The development Compose file keeps its existing ports.
- [x] Verified the hashes and loaded the four adapters using the five local-only ONNX files below. Transfer these files securely into the matching server paths before building workers.
  - backend/workers/torch/models/andreygermanov_yolov8_caries_detector/model.onnx
  - backend/workers/torch/models/khaled_ghanem_ocular_disease_classification/cataract.onnx
  - backend/workers/torch/models/khaled_ghanem_ocular_disease_classification/glaucoma.onnx
  - backend/workers/torch/models/pamixsun_glaucoma/model.onnx
  - backend/workers/tf/models/ghifar_khder_knee_osteoarthritis_classification/model.onnx
- [ ] Owner finishes Oracle Free Tier signup in Chrome. Check free VM capacity, then provision a zero-cost instance. Verify resource and architecture compatibility on the VM.
- [ ] Point a DNS name at the VM, set API_DOMAIN in backend/.env, and provision the private keys. Preserve the existing accounts DB and matching records key when using an existing patient bucket. Use an isolated bucket for synthetic records on a fresh database.
- [ ] From backend/, run docker compose -f docker-compose.yml -f compose.production.yml up -d --build using Docker Compose 2.24.4 or newer. Confirm HTTPS health and test the model workers.
- [ ] Set EXPO_PUBLIC_API_URL in Vercel to the verified HTTPS URL and redeploy the web app. Test login, screening, sync, and recovery after a server restart using synthetic data. The current website serves the frontend and returns 404 for /api/health.

## Current deployment checklist

- [x] Verified team and repository in Chrome. Pushed static web configuration to GitHub. Vercel import set to repository root, Other, npm run export:web, output dist.
- [x] Submitted Deploy. Vercel accepted email verification and queued the build from GitHub.
- [x] Vercel production frontend deployed at https://curanex-app.vercel.app. Confirmed the sample profile, web assets and onboarding in Chrome. /doctor and /onboarding returned 200. /api/health returned 404 because the API has not been hosted. No live medical scoring or cloud sync on the public website.
- [ ] Deploy the API, Redis and model workers on a persistent server. Supply the original accounts DB and matching RECORDS_KEY securely. Never start a fresh numeric account database against an existing patient bucket. Ensure the accounts volume is writable and encrypted key material survives restarts. Keep worker endpoints private.
- [ ] Configure EXPO_PUBLIC_API_URL with the HTTPS API origin, set CORS, rebuild and test from another device with the development computer off. Test storage recovery and pending status. Use synthetic information only until independent clinical review.
- [ ] Complete all-device, voice, load, data-retention, access control and screening validation before real health use. No clinical launch sign-off.

## Current regression results

- [x] Live synthetic private bucket round trip: upload, signed download, account folder separation and reloading a watch reading after clearing memory. Test files deleted. Mocked outage/restart tests check encrypted retries. Reads fail visibly rather than silently returning empty data. The earlier connection error did not recur, so its original network cause remains unknown.
- [x] Full local backend run: 181 passed. TypeScript and the Expo static export passed.
- [x] Kaggle malaria ONNX and packaged active ONNX have identical SHA-256. The elbow model uses a different MURA export. No weights retrained.
- [x] Reproduce locally from backend with .venv/Scripts/python.exe tools/check_screening_views.py when the optional evaluation data are available. No user files or patient images in the commit.
- Elbow X-ray: 158 MURA validation studies with at most four JPEG views, 66 abnormal and 92 normal. First image: TP 52, FN 14, TN 80, FP 12. Averaging study scores: TP 53, FN 13, TN 79, FP 13. Both 132/158 correct. A change in error mix, no overall gain. Old 40-image handoff figures are historical and did not reproduce exactly.
- Malaria: the mirrored view is a consistency check. Disagreement returns inconclusive for lab review, never a synthetic probability. Count inconclusives and rejected inputs separately. The replay used 1,469 labeled cells with 131 missing image entries. Among 718 positive cells, 654 flagged, 40 were missed and 24 went to review. Among 751 negatives, 565 cleared, 132 were false alerts and 54 went to review. Do not treat the 78 review cases as correct predictions. An individual cell does not establish a patient's status. No new independent clinical validation.

## Previous local checks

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
