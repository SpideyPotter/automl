Paste this to the coding agent working on the Android app, in the app's folder,
after copying in the new `CLAUDE.md`, `docs/android-app-spec.html` and `docs/openapi.json`.

---

The server and the spec moved to version 5. Read CLAUDE.md, then the section
"What changed in v5" at the top of docs/android-app-spec.html, then the screens it
links to. docs/openapi.json has the new paths (`GET /goals`,
`GET /datasets/{id}/sample.jpg`). Fields inside the study, dataset and goal responses
are listed in the spec's endpoint table, because the schema doesn't describe them.

Nothing was removed or renamed, so the app builds and runs as it is. Make the
changes in this order, and after each one run the tests and click through the
changed screens on the emulator against the local stub server (pull the server repo
first: `git -C ~/automl-server pull && uv sync --extra fetchers --extra llm --extra dev`):

1. Status words: use `state_text`, `status_text` and `phase {text, tone}` everywhere a
   status is shown, with the tone's dot colour. Remove the raw enum badges.
2. Agent tab: bottom navigation with Agent and Studies. Move the goal flow into the
   Agent tab (step trail, large prompt, image cards, "Your goals" from GET /goals).
   Remove the "What do you want to detect?" button from Studies.
3. Pictures: a reusable SampleImage composable (image, boxes coloured by cls % 5, first
   box of each label tagged, dark "No sample image" frame for null). Use it in search
   results, Studies rows, the dataset card, New study and Your goals. Images go through
   the app's OkHttp client so the token is sent.
4. Studies rows: picture, name, dataset_name, experiment count, best mAP, phase.
5. Study screen in the new order: header with phase, dataset card, goal card, Results
   (verdict line plus leaderboard of finished runs), In progress, Didn't finish
   (failure_groups with Retry), cancelled runs collapsed.
6. Retry: "Retry these N" on failure groups, "Retry this run" / "See the retry" on the
   Run screen, both via POST /studies/{id}/retry.
7. New study: picture tiles of ready datasets instead of the dropdown.
8. Failed datasets: show `problem.message` and `problem.hint`.
9. Goal plan as a table (model, epochs, image size, batch), and "Dataset picked by the
   agent: <title>, licensed <license>".

Update the MockWebServer fixtures from real responses of the updated stub server
(GET /studies, /studies/{id}, /datasets, /datasets/{id}, /goals) before changing the
repositories. Tell me after each step what changed and how to see it.
