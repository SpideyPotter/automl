# AutoMl Android app

You are building the Android client for AutoMl, a server that trains object
detection models on a GPU. The phone starts studies, queues experiments,
watches training live, asks questions about results, and lets admins approve
model code that a coding agent on the server wrote. All training and LLM work
happens on the server. The app holds no model code and no API keys.

## Source of truth

- `docs/android-app-spec.html` (version 5): every screen, its fields, validation, buttons,
  and the endpoint each control calls. Open it in a browser. Follow it. Its first
  section, "What changed in v5", lists what an app built to v4 has to change.
- `docs/openapi.json`: the server's real JSON API (FastAPI-generated). Generate
  or hand-write the Retrofit models from it. If the spec and the schema
  disagree, the schema wins. Write the disagreement down in `SERVER_REQUESTS.md`.
- Never call `/ui/...` routes. They are the web UI's HTML forms.

## Stack

- Kotlin, Jetpack Compose, Material 3, min SDK 26, single-activity with Navigation Compose
- Retrofit + OkHttp + kotlinx.serialization (`ignoreUnknownKeys = true`, since the server adds fields)
- okhttp-sse for `/runs/{id}/metrics/stream` and `/runs/{id}/logs/stream`
- Vico for charts, WorkManager for background status checks
- Token and server address in EncryptedSharedPreferences (or DataStore with a Keystore key)
- Hilt for DI, a ViewModel per screen exposing `StateFlow<UiState>`

## API rules (summary; the spec has the full list)

- The base URL is user-entered on the Connect screen. Never hard-code it.
- Sign in with `POST /auth/token {username, password, label}`, then send
  `Authorization: Bearer <token>` on every request, using an OkHttp interceptor.
  A 401 means go back to Connect. `GET /auth/me` returns `{auth, username, role}`.
  When `auth` is false the server has sign-in off: skip the password fields.
- Errors are `{"detail": "text"}`: show the text as is. A 422 has `detail` as a
  list of `{loc, msg}`: map each one to its form field.
- 403 "only an admin can do this": hide approve, reject and setup for `role == "member"`.
- Poll only while a screen is visible and the status isn't final (datasets 3 s,
  studies with active runs 5 s, adapters generating 10 s).
- Chat history lives on the device. Send at most 20 turns of 4000 characters each.
- `experiment-plan` and `chat` can take 60 s: use a longer call timeout for them.
- Confirm every cancel, approve and reject with a sheet that says what will happen.
- Goal to study: `POST /datasets/search {goal}` takes 5-20 s (it searches the web and asks
  the LLM), so give it a 45 s call timeout and a visible "Searching..." state. Then
  `POST /studies/from-goal {goal, candidate}` with the picked candidate object as returned.
  Poll `GET /studies/{id}/goal` every 5 s while `status` is `waiting_for_dataset` or
  `planning`; at `ready`, show `plan.summary` and `plan.models` with a Queue button
  (`POST /studies/{id}/goal/queue`). `failed` shows `error` and a Try again button
  (`POST /studies/{id}/goal/plan`) unless the dataset itself failed. A 409 from either
  means someone already did it: refresh.
- Search results are third-party text (titles, class names, "why"): render them as plain
  text, never as HTML or links other than `page_url`, and show `license` next to each.
- Each candidate may have `preview {image, overlay, boxes[], aspect}`. Show results as image
  cards: draw `image`; if `overlay` is set, stack it on top at the same size (Roboflow's
  boxes, transparent PNG); otherwise draw each of `boxes` (x, y, w, h are 0-1 fractions of
  the image) as a 2 dp outline coloured by `cls % 5`, with the first box of each label
  tagged. No preview: a dark frame saying "No sample image".
- Status words (v5): show the server's plain text, never the raw enum. Runs have
  `state_text`, datasets and goals have `status_text`, studies have `phase {text, tone}`.
  Tone picks the dot colour: ok green, run blue, wait amber, bad red, off grey.
- Dataset pictures (v5): `dataset.sample {image, aspect, boxes[]}` and `sample_image` on
  studies and goals. Draw them like search previews. Load images (`sample.jpg`, run
  artifacts) through the app's OkHttp client so the bearer token is sent. `null`: dark frame.
- Failures (v5): show `failure_groups` from `GET /studies/{id}`, not raw run errors. Each
  group has `message`, `hint`, `run_ids` and `retryable`. Retry with
  `POST /studies/{id}/retry {run_ids}`. A run whose `retried_as` is set shows "See the retry"
  (opens that run) instead of a Retry button.
- Agent tab (v5): bottom navigation has Agent and Studies. "Your goals" is `GET /goals?limit=8`.

## Servers to develop against

1. **Local stub server on this Mac (default).** It's the same API with a fake
   trainer that writes realistic curves, so you need no GPU and no tunnel.
   ```bash
   git clone https://github.com/SpideyPotter/automl.git ~/automl-server
   cd ~/automl-server && uv sync --extra fetchers --extra llm --extra dev
   uv run automl user add dev --role admin      # password: 10+ characters
   uv run automl user add member1               # to test the member role
   AUTOML_AUTH=true uv run automl start local --host 127.0.0.1 --port 8000
   ```
   A small dataset to create studies with:
   `https://github.com/ultralytics/assets/releases/download/v0.0.0/African-wildlife.zip`.
   The assistant and coding agent screens need `AUTOML_LLM_API_KEY` in
   `~/automl-server/.env`. Without it, those endpoints return 503: test that state too.
2. **The real DGX server**, through an SSH tunnel from the Mac (ask the user to open it):
   `ssh -N -L 8000:localhost:8000 <user>@<dgx-head-node>`. It's the same address,
   so the app doesn't change.

Reaching the Mac's `localhost:8000` from Android:
- Emulator: `http://10.0.2.2:8000`
- USB phone: `adb reverse tcp:8000 tcp:8000`, then `http://localhost:8000`
- Allow cleartext HTTP only in the debug build, and only for `10.0.2.2` and
  `localhost`, through `res/xml/network_security_config.xml` in `src/debug/`.
  Release builds are HTTPS-only.

Don't change the server repo. If the app needs something from the API, add it
to `SERVER_REQUESTS.md` with the endpoint, the request and response shape, and why.

## Milestones (finish and demo each one before the next)

1. Project skeleton, Connect screen (address, sign-in, Test connection), token storage, interceptor.
2. Studies list, Study screen (dataset card, leaderboard, runs), Run screen with polling.
3. Live run: load `/events` history, then SSE metrics into the chart, plus the Logs tab via SSE. Reconnect with backoff.
4. Forms: New study, Add experiments (models from `/training/models`), cancel run or study, 400 and 422 error mapping.
5. Plan with assistant, Ask.
6. Start from a goal (the main way in): on the Studies screen, the primary button opens
   "What do you want to detect?" -> candidate list (title, source, images, license, class
   chips, why; candidates with `supported: false` are shown greyed with no button) ->
   Use this dataset -> Study screen with a Goal card (status, plan, Queue / Try again).
   Keep "New study from a link" as the secondary action.
7. Request a model, Review a model (attempts, View code, approve/reject for admins), the Models tab (`GET /studies/{id}/adapters`).
8. Server screen, sign out, WorkManager checks that notify on run finished, plan ready, and model needs review.
9. Catch up to v5 (for an app built to v4): see `UPDATE_PROMPT.md` and "What changed in v5" in the spec.

## Testing

- Unit-test every repository with OkHttp MockWebServer, using JSON fixtures copied
  from real responses of the local stub server, error bodies included (400, 401, 403, 409, 422, 503).
- After each milestone, run the app on the emulator against the local stub
  server and click through the milestone's screens.
- Accessibility: content descriptions on icon buttons, 48 dp touch targets,
  and it should work with font scale 1.3.
