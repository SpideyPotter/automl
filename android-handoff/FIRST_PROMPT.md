Read CLAUDE.md, docs/android-app-spec.html and docs/openapi.json.

Create a new Android project in this folder following CLAUDE.md (Kotlin, Compose,
Material 3, Hilt, Retrofit, kotlinx.serialization, okhttp-sse). Then do
milestone 1 only: the Connect screen with server address, username, password,
"Sign in" and "Test connection"; encrypted token storage; an OkHttp interceptor
that adds the bearer token and sends a 401 back to Connect; and a debug-only
network security config that allows cleartext to 10.0.2.2 and localhost.

Write MockWebServer tests for sign-in success, wrong password (401), the
server being unreachable, and sign-in turned off (/auth/me returns auth=false).
Then tell me how to run it on the emulator against the local stub server.
