# p2a-mcp HTTP API Endpoints

Comprehensive documentation of all HTTP API endpoints used by the Dioxus frontend to interact with the p2a-mcp backend.

**Base URL**: `http://localhost:8080` (configurable)
**Frontend Default Port**: `8081` (for Dioxus dev server)
**Backend Port**: `8080` (for MCP server)

Examples in this document marked "captured" are real responses of a sandboxed server, with ids shortened. How the server is deployed (local, with an access token, or as an open public server) changes which routes exist and which limits apply; [docs/guides/DEPLOYMENT.md](docs/guides/DEPLOYMENT.md) describes the modes and every configuration knob.

---

## Route index

| Method | Path | Feature | Availability | Caller's session |
|---|---|---|---|---|
| GET | `/health` | `http` | always; never needs a token | none |
| POST | `/api/sessions` | `http` | always | creates one |
| GET | `/api/sessions` | `http` | Authenticated; Local only with `--expose-enumeration`; never in OpenPublic | none |
| GET | `/api/sessions/{id}` | `http` | always | path id |
| DELETE | `/api/sessions/{id}` | `http` | always | path id |
| GET | `/api/files` | `http` | as `GET /api/sessions` | none |
| GET | `/api/tools` | `http` | always | none |
| POST | `/api/tools/{name}` | `http` | always | body `session_id` |
| GET | `/ws` | `websocket` | Local and Authenticated; OpenPublic only with `P2A_ENABLE_WS` | `auth` message |
| POST | `/api/llm/chat` | `llm` | always | body `session_id` |
| POST | `/api/llm/chat/stream` | `llm` | always | body `session_id` |
| GET | `/api/llm/models` | `llm` | always | none |
| POST | `/api/llm/models` | `llm` | always | none |
| GET | `/api/llm/env-keys` | `llm` | always | none |
| POST | `/api/llm/generate-title` | `llm` | always | none |
| POST | `/api/conversations` | `db` | with the session database | body `session_id` |
| GET | `/api/conversations` | `db` | with the session database | `X-P2A-Session-Id` |
| GET | `/api/conversations/{id}` | `db` | with the session database | `X-P2A-Session-Id` |
| GET | `/api/conversations/{id}/full` | `db` | with the session database; answers as `GET /api/conversations/{id}` | `X-P2A-Session-Id` |
| PUT | `/api/conversations/{id}` | `db` | with the session database | `X-P2A-Session-Id` |
| DELETE | `/api/conversations/{id}` | `db` | with the session database | `X-P2A-Session-Id` |
| POST | `/api/conversations/{id}/archive` | `db` | with the session database | `X-P2A-Session-Id` |
| GET | `/api/conversations/{id}/messages` | `db` | with the session database | `X-P2A-Session-Id` |
| POST | `/api/conversations/{id}/messages` | `db` | with the session database | `X-P2A-Session-Id` |
| DELETE | `/api/conversations/{id}/messages` | `db` | with the session database | `X-P2A-Session-Id` |
| POST | `/api/conversations/{id}/messages/clear` | `db` | with the session database; answers as `DELETE /api/conversations/{id}/messages` | `X-P2A-Session-Id` |
| GET | `/api/conversations/{id}/tool-calls` | `db` | with the session database | `X-P2A-Session-Id` |
| DELETE | `/api/messages/{id}` | `db` | with the session database | `X-P2A-Session-Id` |
| GET | `/api/messages/{id}/tool-calls` | `db` | with the session database | `X-P2A-Session-Id` |
| GET | `/api/sessions/{session_id}/settings` | `db` | with the session database | path id |
| PUT | `/api/sessions/{session_id}/settings` | `db` | with the session database | path id |
| GET | `/api/sessions/{session_id}/datasets` | `db` | with the session database | path id |
| POST | `/api/sessions/{session_id}/datasets/reload` | `db` | with the session database | path id |
| GET | `/api/db/health` | `db` | with the session database | none |
| GET | `/api/db/stats` | `db` | with the session database; never in OpenPublic | none |

- The `db` routes exist when the server is built with the `db` feature and its session database opens. The database is in memory unless `P2A_DB_PATH` names a directory.
- With `P2A_ACCESS_TOKEN` set, every route except `/health` and CORS preflight needs `Authorization: Bearer <token>`.
- A route that is not registered in the server's mode answers 404 with an empty body (`GET /api/sessions` answers 405 there, because `POST /api/sessions` exists).
- With the session database, a stored session within its TTL (a server with a SurrealKV store, `P2A_DB_PATH`, after a restart; a store written by 0.5.0 or earlier is moved aside to `<path>.surrealdb2-<timestamp>` and a new one started) is taken back by every route that takes a session id and by the websocket `auth` message; when the session table is full the HTTP routes answer 503 `capacity`.
- The tools a server has depend on its build: without the `database` feature (CI's `--no-default-features --features http,llm,auth,websocket`) the seven `db_*` tools are missing; the default build, `full` and `embedded` have them.

---

## Session Management

### Create Session
```
POST /api/sessions
```

**Request:**
```json
{
  "user_id": null  // optional
}
```

`user_id` is optional: at most 128 bytes of `A-Z a-z 0-9 . _ @ -`, else 400 `invalid_arguments`. In open public mode it is ignored and not stored.

**Response** (201, captured):
```json
{"success":true,"data":{"session_id":"51963a14-…"}}
```

When the session table is full (`P2A_MAX_SESSIONS`), the server evicts the least recently used session that has been idle long enough (`P2A_SESSION_EVICT_IDLE_MINUTES`, 10 minutes in the hosted profile). If none qualifies, it answers (captured):

```
HTTP/1.1 503 Service Unavailable
retry-after: 60

{"success":false,"error":"Maximum number of sessions reached","code":"capacity"}
```

### Get Session Info
```
GET /api/sessions/{session_id}
```

**Response** (captured):
```json
{"success":true,"data":{"id":"51963a14-…","created_at":"2026-10-22T18:50:10.550383406Z","last_accessed":"2026-10-22T18:50:10.563349368Z","dataset_count":0,"user_id":null}}
```

An unknown session answers 404 `not_found`, an expired one 410 `session_expired`.

### List Sessions
```
GET /api/sessions
```

Registered only with an access token, or on a local server started with `--expose-enumeration`; never in open public mode (see the route index).

**Response:**
```json
{
  "success": true,
  "data": [
    {
      "id": "abc123def456",
      "created_at": "2026-03-07T10:30:00Z",
      "last_accessed": "2026-03-07T10:35:00Z",
      "dataset_count": 2
    }
  ]
}
```

### Delete Session
```
DELETE /api/sessions/{session_id}
```

Answers 204. Before the answer, the session leaves the server's session table, so later requests no longer find it (`GET /api/sessions/{id}` and tool calls answer 404, a chat stream ends with "Session not found"), and, with the session database, its stored conversations, messages, tool calls, settings and dataset records are deleted. Its datasets go with the session (their memory is freed once no call still running in it holds them). Its data directory (when session directories are on, `P2A_SESSION_DIRS`) is removed off the request: the deletion queues the removal on the server's blocking thread pool before it answers and does not wait for it, so the directory can still exist for a moment after the 204. Once the removal has started, no call (one still running in the deleted session, say) can create the directory again for that id while the server remembers the id as removed, which it does for the most recent 65,536 removed sessions. An unknown session answers 404.

### List Files
```
GET /api/files?path={directory}
```

A directory listing inside the server's data root. Registered as `GET /api/sessions` is; never in open public mode.

---

## Dataset Management

### List Datasets in Session
```
GET /api/sessions/{session_id}/datasets
```

The path id is the caller; it must be a live session (404 otherwise), and a `X-P2A-Session-Id` header that names another session answers 404. `in_memory` says whether the session holds the data now: after a server restart a listed dataset is `false` until it is reloaded or added again. `column_types` gives the type of each listed column (`integer`, `number`, `text`, `logical`, `date`, `datetime`, `category` or `other`) from the data the session holds, and is absent when it holds none. `column_names` holds the dataset's first column names, at most 1,000 of them and 64 KiB; `column_count` is its full width. A dataset loaded with `na_strings` lists them as `na_strings`, and a Stata file loaded with `value_labels` lists the option (`codes` or `text`) as `value_labels`. Every dataset a tool call on `POST /api/tools/{name}` or in the chat's tool loop puts in the session is listed, not only those of `load_dataset`, `upload_dataset` and `create_dataset`: after each such call the server records each dataset with no row, updates a row whose counts or column names changed, and removes the row of a dataset the call removed. A dataset a tool made in the session has no `source_path` and the `source_type` `generated` (`generate_random_data`) or `derived` (any other tool: a filter, a join, an import); so has a loaded dataset that a tool other than a loader changed in place. Where one session's calls can overlap (several calls at a time per session, as with limits off), a call during which a loader (`load_dataset`, `upload_dataset`, `create_dataset`) also ran takes no source away and deletes no loaded dataset's row, so a loaded dataset it changed in place keeps its source until a later call changes it again; a row another call wrote after this call read the list is left as that call wrote it. The rows count against the session's `session_db_bytes`, and under that budget a session keeps at most 1,000 rows; a dataset whose row would pass either has no row here. Rows of generated and derived datasets count as loaded ones do, so a session that makes many intermediate datasets can leave a later `load_dataset` unlisted, and not reloaded after a restart, and leaves less of the budget to its conversations. Tool calls over the WebSocket (`/ws`) neither write nor update rows: a dataset only such a call made or changed is not listed, or keeps the row it had.

**Response** (captured):
```json
{"success":true,"data":[{"id":"37962139-…","session_id":"51963a14-…","name":"sales","source_path":"sales.csv","source_type":"csv","row_count":5,"column_count":3,"column_names":["price","sqft","bedrooms"],"loaded_at":"2026-10-22T18:50:10.614694894+00:00","file_size_bytes":85,"in_memory":true,"column_types":["number","number","integer"]}]}
```

### Reload All Datasets in Session
```
POST /api/sessions/{session_id}/datasets/reload
```

The reload runs as one governed call (memory admission, the session's slot, the deadline) inside the session's data directory. Each source file is checked before parsing as `load_dataset` checks it: it must fit `load_file_bytes`, and a Parquet file whose decoded dataset would exceed the dataset quotas is refused before it is decoded, with `load_dataset`'s refusal. Each reloaded dataset must also fit the dataset quotas once loaded. A dataset refused by any of these checks is reported in `failed`. A `failed` entry's `error` is the `load_file_bytes` refusal (as in the example below), a dataset-quota refusal, `path is not inside this session's data directory` or `the file could not be loaded`, the text for any file the loader fails on and for a file whose size cannot be read (followed by `: ` and the reason only for a Parquet file the check will not read, or a check the call's deadline stopped); none of them holds a server path. A dataset loaded with `na_strings` is read with them again, and a Stata file loaded with `value_labels` is read with that option again (so `text` does not come back as the codes). A dataset the session holds now is left out: it is neither loaded again nor listed in any of the three lists. Only a dataset loaded with `load_dataset` has a source path to reload; uploaded and inline (`create_dataset`) datasets are reported in `skipped` with the reason `no source path stored`, and datasets a tool made in the session (`source_type` `generated` or `derived`) with `made in the session by a tool, not loaded from a file; run that step again to rebuild it`. A governor refusal answers like a refused tool call (see [Errors](#errors-status-codes-and-retries)).

**Request:** (empty body)
```json
{}
```

**Response:**
```json
{
  "success": true,
  "data": {
    "succeeded": ["sales_data", "customer_data"],
    "failed": [
      {
        "name": "archive_data",
        "source_path": "archive.csv",
        "error": "the file needs 70000000 (load_file_bytes), which exceeds this server's limit of 67108864"
      }
    ],
    "skipped": [
      {
        "name": "temp_data",
        "reason": "no source path stored"
      }
    ]
  }
}
```

---

## Tool Management

### List Available Tools
```
GET /api/tools
```

One entry per tool of this build, sorted by name (abridged here: one entry, two of its properties, descriptions shortened). Every input schema has `"additionalProperties": false`: an argument the tool does not take is refused.

**Response:**
```json
{
  "success": true,
  "data": [
    {
      "name": "load_dataset",
      "description": "Load a dataset from a file. Supports CSV, Parquet, Excel (xlsx, xls, xlsb, ods), Stata (dta), and SAS (sas7bdat) formats. ...",
      "input_schema": {
        "type": "object",
        "properties": {
          "path": {"type": "string", "description": "Path of the data file, relative to the server's data directory ..."},
          "name": {"type": ["string", "null"], "description": "Optional name to identify this dataset. ..."}
        },
        "required": ["path"],
        "additionalProperties": false
      }
    }
  ]
}
```

### Call a Tool
```
POST /api/tools/{tool_name}
```

**Request** (`POST /api/tools/load_dataset`):
```json
{
  "session_id": "51963a14-…",
  "arguments": {
    "path": "sales.csv",
    "name": "sales"
  }
}
```

Paths resolve inside the server's data directory (`P2A_DATA_ROOT`), and in open public mode inside the session's own directory; a relative path is the normal form.

`arguments` is a JSON object that names each parameter, as the tool's input schema lists them; leaving it out, or sending `null`, is the empty object. Any other value, such as the values in a JSON array by position, answers 400 `invalid_arguments` before the tool runs. The `args` of a WebSocket `tool` message are refused the same way (an `error` with code `invalid_arguments`), and so is a tool call a model makes in the chat loop (the model gets the refusal as the tool's error). In the chat loop an argument string that is not JSON, such as one cut off at the model's token limit, is refused as a string instead of running with the tool's defaults; an empty one is the empty object. With request limits on (the hosted profile), an object inside the arguments that the limits read fields of, such as a `generate_report` section, must be an object too: sent as an array it answers 422 `limit_exceeded`, with `details.parameter` its path (`sections[]`) and `details.limit` `a JSON object`.

**Response** (captured):
```json
{"success":true,"data":{"success":true,"content":[{"type":"text","text":"Successfully loaded dataset 'sales'\n\nDimensions: 5 rows x 3 columns\n\nColumns:\n  - price (f64): 0 nulls (0.0%)\n  - sqft (i64): 0 nulls (0.0%)\n  - bedrooms (i64): 0 nulls (0.0%)"}]}}
```

A tool that runs and fails still answers HTTP 200, with `data.success: false` (captured):

```json
{"success":true,"data":{"success":false,"content":[{"type":"text","text":"Failed to load dataset: File not found: missing.csv"}],"error":"Failed to load dataset: File not found: missing.csv"}}
```

Where a `response_bytes` cap applies, the `error` copy is cut so that `content` and `error` together stay within it, and an error message longer than the cap is cut to it; a cut text ends with ` [cut: response_bytes]` (when `content` leaves no room for that marker, the copy is the marker alone).

An argument the tool does not take is refused before the tool runs: 400 `invalid_arguments`, with serde's message naming the field and listing the accepted ones (abridged):

```json
{"success":false,"error":"Failed to parse arguments for 'regression_ols': unknown field `robust_type`, expected one of `dataset`, `y`, `x`, ...","code":"invalid_arguments"}
```

The same holds for limits a tool checks while it runs (file size, export size, join output, table cells), and for the free-form DuckDB tools in the hosted profile: while `sql_freeform` is false (the hosted default; `P2A_LIMIT_OVERRIDES=sql_freeform=true` re-enables them), `db_duckdb_query` and `db_query_file` answer with a tool error whose text is "free-form SQL is not available on the public demo; load the file with load_dataset instead". `db_sqlite_query` and the table and schema tools are not affected.

Every call runs under the server's execution governor. An unknown session answers 404 `not_found` ("Session not found") and an expired one 410 `session_expired` ("Session expired"). An unknown tool, invalid arguments, a request limit, a quota, a busy session or server, memory pressure and the deadline answer with the error contract below (400, 422, 429, 503 or 504, with `code`).

---

## LLM Chat Endpoints

Both chat routes take a slot of the session for as long as they run. In the hosted profile a session runs one chat request at a time (`llm_streams_per_session`); a second answers 429 with `code` `session_busy` and `Retry-After: 2`.

The session is looked up again before each tool call the model makes, as for `POST /api/tools/{name}`. Once it has been deleted, evicted or has expired, that call does not run and the chat ends there: `/api/llm/chat` answers 404 with `code` `session_not_found` (410 `session_expired`), and the stream ends with an `error` event ("Session not found: ..." / "Session expired ..."). A chat notices the removal at its next tool call; until it ends (at that call, or when the model's current answer ends) the removed session's datasets stay in memory. A tool the assistant may not call (an internal tool, or a name no tool has) is refused as that tool's error text, and the chat goes on.

### Non-Streaming Chat
```
POST /api/llm/chat
```

**Request:**
```json
{
  "session_id": "abc123",
  "message": "What's the correlation between price and demand?",
  "history": [
    {
      "role": "user",
      "content": "Load the sales data"
    },
    {
      "role": "assistant",
      "content": "I've loaded the sales data with 1000 rows..."
    }
  ],
  "provider": {
    "provider_type": "openai",
    "api_key": "sk-...",
    "model": "gpt-4o-mini",
    "temperature": 0.7,
    "max_tokens": 2000
  },
  "interpret": true,
  "conversation_id": "e104f3c9-…",
  "retrieve_history": true
}
```

- `interpret` (default `true`): after a round of tool calls the model is called again with the results, until it answers without calling a tool; the answer is the model's final message. With `false` the loop stops after the first round and answers that round's calls and results without calling the model again. Tools run in both modes.
- `history` is sent before `message` and takes precedence over the stored history. A last `history` entry that is a user turn without tool results and whose text equals `message` is dropped, since the route appends `message` itself. A message that carries both `tool_calls` and `tool_results` (the answer with `interpret: false`) can be sent back as it is; each result reaches the model right after its call.
- `conversation_id` (servers with the `db` feature): the conversation must belong to `session_id`, otherwise the answer is 404 `not_found` "Conversation not found", before anything is stored or sent to the provider. With an empty `history` and `retrieve_history: true` (the default) the conversation's stored messages are the history. The reply is stored in the conversation as an assistant message, with its tool calls. The user's `message` is not stored (post it with `POST /api/conversations/{id}/messages`). The streaming route does the same.
- `max_tool_iterations`: model calls per request (default 25), clamped to `llm_max_tool_iterations` (25 hosted, 50 otherwise).

A model round runs at most 16 tool calls; the calls past them do not run and answer with an error result ("not run: a round may make at most 16 tool calls; make the rest in the next round"), so the model can make them in its next round. One tool name may appear in at most 3 rounds of a request (calls of one tool in the same round count once): a round that would be its fourth stops the loop before it runs. The loop also stops on a round that repeats the previous one exactly and at the `max_tool_iterations` cap. A stopped loop answers with a note. When the model wrote no text, the note is "Analysis stopped: tool '<name>' was called in more than 3 rounds. Ask again with a narrower request.", "Analysis detected a repeated tool call pattern and stopped. Please try rephrasing your request." or "Analysis stopped at the limit of model calls for one request before the model wrote an answer. Ask again with a narrower request.". When it did, the answer is its last text, a blank line and the note worded for that case: "Analysis stopped: tool '<name>' was called in more than 3 rounds, so the answer above may be incomplete. Ask again with a narrower request.", the repeat note unchanged, or "Analysis stopped at the limit of model calls for one request, so the answer above may be incomplete. Ask again with a narrower request.". A tool's error result reaches the model as an error (its text starts with `Error: `).

**Response** with `interpret: true`: the model's final message; the tools that ran are reported only by the stream route's events.
```json
{"success":true,"data":{"message":{"role":"assistant","content":"The correlation between price and demand is -0.62 ..."}}}
```

**Response** with `interpret: false`: the first round's calls and their results. Tool-call ids are `call_<request>_<n>`: `<request>` is 12 hex digits drawn for each chat request and `<n>` counts its calls from 1, so ids do not repeat within a conversation.
```json
{
  "success": true,
  "data": {
    "message": {
      "role": "assistant",
      "content": "**regression_ols**:\nOLS Regression Results ...",
      "tool_calls": [
        {"id": "call_4f9a1c2e7b3d_1", "name": "regression_ols",
         "arguments": {"dataset": "sales_data", "y": "demand", "x": ["price"]}}
      ],
      "tool_results": [
        {"tool_call_id": "call_4f9a1c2e7b3d_1", "content": "OLS Regression Results ...", "is_error": false}
      ]
    }
  }
}
```

### Streaming Chat (SSE)
```
POST /api/llm/chat/stream
```

**Request:** the fields of the non-streaming route, with the same meaning.
```json
{
  "session_id": "abc123",
  "message": "What's the correlation?",
  "history": [...],
  "provider": {...},
  "interpret": true
}
```

A `conversation_id` the session does not own ends the stream with an `error` event "Conversation not found", before anything is stored or sent to the provider. Closing the SSE connection stops the tool loop.

An unknown or expired `session_id` does not change the HTTP status: the response is 200 and the stream ends with an `error` event ("Session not found" / "Session expired", `code` `not_found` / `session_expired`). A busy session (one already running `llm_streams_per_session` chat requests; 1 in the hosted profile) is refused before the stream starts, with 429 `session_busy`.

**Response:** Server-Sent Events (SSE) stream with events:

#### Event 1: Status
```json
{
  "type": "status",
  "message": "Starting analysis..."
}
```

#### Event 2: Tool Start
```json
{
  "type": "tool_start",
  "tool": "load_dataset",
  "arguments": {
    "path": "sales.csv",
    "name": "sales_data"
  }
}
```

#### Event 3: Tool End
```json
{
  "type": "tool_end",
  "tool": "load_dataset",
  "elapsed_ms": 1234,
  "result": "Successfully loaded dataset 'sales_data'",
  "status": "success"
}
```

`status` is `success`, or `error` when the call failed or the tool answered with an error result.

#### Event 4: Tool Result (for visualization tools)
```json
{
  "type": "tool_result",
  "images": [
    {
      "data": "iVBORw0KGgoAAAANSUhEUgA...",
      "mime_type": "image/png",
      "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" ...>...</svg>"
    }
  ]
}
```

`svg` is the chart's vector version, at most 1 MiB; it is absent when the chart would need more. The tool routes answer it on an image item too, unless the result would then pass `response_bytes`. It is never sent to the model, and MCP clients (stdio) do not get it.

#### Event 5: Content (streaming LLM response)
```json
{
  "type": "content",
  "text": "Based on the analysis, the correlation"
}
```

```json
{
  "type": "content",
  "text": " is 0.87, indicating a strong positive relationship."
}
```

#### Event 6: Done (final message)
```json
{"type": "done", "message": {"role": "assistant", "content": "Based on the analysis, the correlation is 0.87..."}}
```

With `interpret: true` the message is the model's final answer, as in the non-streaming response; with `interpret: false` it carries `tool_calls` and `tool_results` as shown there.

#### Event 7: Error
```json
{
  "type": "error",
  "error": "Ollama returned HTTP 500; the provider is unavailable; try again later",
  "code": "upstream_error"
}
```

`code` is the code the JSON routes give the same refusal: `invalid_provider`, `upstream_error`, `upstream_timeout`, `provider_unavailable`, a session code (`not_found`, `session_not_found`, `session_expired`) or a governor code. A tool's error does not end the stream; it is reported in its `tool_end` event.

**SSE Format Details:**
- Each event is sent as a line: `data: <JSON>`
- Events are separated by newlines
- Client should parse each line after `"data: "` as JSON
- Stream ends after `done` or `error` event
- Keep-alive: server sends ping every 15 seconds if no data

### List Available LLM Models
```
GET /api/llm/models
POST /api/llm/models
```

`GET` lists the models of the server's default local Ollama endpoint (`http://localhost:11434`, its `/api/tags`). `POST` takes the provider settings of the chat routes and lists that provider's models; without a provider it answers as `GET`.

**Request** (`POST`):
```json
{
  "provider": {
    "provider_type": "openai",
    "api_key": "sk-...",
    "model": "gpt-4o-mini"
  }
}
```

**Response** (200):
```json
{
  "success": true,
  "data": {
    "provider": "ollama",
    "models": [
      "llama3.2:latest",
      "qwen2.5:7b"
    ]
  }
}
```

The default endpoint must pass the server's LLM egress policy, which allows it only while `llm_allow_loopback` is true (the Off profile's default) and `P2A_LLM_ALLOWED_HOSTS` is unset or lists `localhost`. Otherwise `GET` answers 503 `provider_unavailable` without contacting anything. The hosted profile, which open public mode implies, sets `llm_allow_loopback=false`, so a hosted server answers this unless `P2A_LIMIT_OVERRIDES` sets `llm_allow_loopback=true` and `P2A_LLM_ALLOWED_HOSTS` is unset or lists `localhost` (the shipped `deploy/fly.toml` lists only the three provider hosts) (open public server):

```
HTTP/1.1 503 Service Unavailable

{"success":false,"error":"LLM provider not available: the default local Ollama endpoint is not enabled on this server","code":"provider_unavailable"}
```

When the default endpoint is allowed but Ollama is not running or does not answer, `GET` also answers 503 `provider_unavailable`, with `"error": "LLM provider not available: "` followed by the reason. `POST` applies the egress and key policy of the chat routes to its provider: a refused endpoint or a missing key answers 400 `invalid_provider`, and a failed list answers with the chat routes' status and code (502 `upstream_error`, 503 `provider_unavailable`, 504 `upstream_timeout`).

### Get LLM Environment Keys
```
GET /api/llm/env-keys
```

Whether the server would supply its own key for each provider. In the hosted profile (`llm_server_keys=false`) the server does not use its own keys, so both are `false` (captured from an open public server):

```json
{"success":true,"data":{"openai":false,"anthropic":false}}
```

### Generate Conversation Title
```
POST /api/llm/generate-title
```

**Request:**
```json
{
  "user_message": "Load the sales data and analyze it",
  "assistant_response": "I'll help you load and analyze the data...",
  "provider": {
    "provider_type": "openai",
    "model": "gpt-4o-mini"
  }
}
```

**Response:**
```json
{
  "success": true,
  "data": {
    "title": "Sales Data Analysis"
  }
}
```

---

## Conversation Management

Every `/api/conversations/{id}*` and `/api/messages/{id}*` request names the caller's session in the `X-P2A-Session-Id: <session id>` header; the `?session_id=` query parameter is accepted as a fallback. Without either the answer is 400 `invalid_arguments` (captured):

```json
{"success":false,"error":"send the session id in the X-P2A-Session-Id header","code":"invalid_arguments"}
```

A conversation, message or tool call of another session answers 404 `not_found`, exactly as a missing one does (captured):

```json
{"success":false,"error":"Conversation not found","code":"not_found"}
```

`POST /api/conversations` takes the caller from the body's `session_id` (a header that names a different session is a 400). `/api/sessions/{session_id}/settings`, `/datasets` and `/datasets/reload` treat the path id as the caller, which must be a live session.

Limits on what a session stores (hosted values; [DEPLOYMENT.md](docs/guides/DEPLOYMENT.md) lists the others):

- a message, title or settings string longer than `message_bytes` (262,144 bytes) answers 413 `payload_too_large`;
- more than `conversations_per_session` (50) conversations or `messages_per_conversation` (1,000) messages answers 422 `quota_exceeded`;
- `session_db_bytes` (16 MiB hosted, no limit when limits are off) caps the bytes one session's history holds (titles, message contents, tool-call arguments, results and errors) together with its dataset metadata rows (each row's texts, kept column names included, plus 128 bytes): a client write past it answers 422 `quota_exceeded`, text the server produces is truncated to the room left, a dataset whose row would pass it is loaded but not listed in `GET /api/sessions/{id}/datasets`, and deleting a conversation or a message frees its bytes;
- while the server is low on memory, writes answer 503 `memory_pressure` with `Retry-After: 15`.

Captured from an open public server:

```json
{"success":false,"error":"message is 300000 bytes; this server accepts at most 262144 bytes per message","code":"payload_too_large"}
```

```json
{"success":false,"error":"this session already has 50 conversations, the most this server keeps; delete one first","code":"quota_exceeded"}
```

### List Conversations
```
GET /api/conversations?session_id={session_id}
```

**Response:**
```json
{
  "success": true,
  "data": [
    {
      "id": "conv_001",
      "session_id": "abc123",
      "title": "Sales Analysis",
      "created_at": "2026-03-07T10:00:00Z",
      "updated_at": "2026-03-07T10:30:00Z",
      "is_archived": false,
      "message_count": 5,
      "last_message_preview": "Based on the analysis, correlation is..."
    }
  ]
}
```

### Create Conversation
```
POST /api/conversations
```

**Request:**
```json
{
  "session_id": "abc123",
  "title": "New Analysis"
}
```

**Response:**
```json
{
  "success": true,
  "data": {
    "id": "conv_new",
    "session_id": "abc123",
    "title": "New Analysis",
    "created_at": "2026-03-07T11:00:00Z",
    "updated_at": "2026-03-07T11:00:00Z",
    "is_archived": false,
    "message_count": 0
  }
}
```

### Get Conversation
```
GET /api/conversations/{conversation_id}
```

**Response** (captured): the conversation and its messages.
```json
{"success":true,"data":{"conversation":{"id":"e104f3c9-…","session_id":"51963a14-…","title":"Sales analysis","created_at":"2026-10-22T18:50:10.649869292+00:00","updated_at":"2026-10-22T18:50:10.673463679+00:00","is_archived":false,"message_count":1,"last_message_preview":"Regress price on sqft"},"messages":[{"id":"4ea7256f-…","conversation_id":"e104f3c9-…","role":"user","content":"Regress price on sqft","created_at":"2026-10-22T18:50:10.672294916+00:00"}]}}
```

### Get Conversation with Messages
```
GET /api/conversations/{conversation_id}/full
```

Answers exactly as `GET /api/conversations/{conversation_id}` (an alias kept for older clients).

### Update Conversation
```
PUT /api/conversations/{conversation_id}
```

**Request:** `title`, `is_archived` or both:
```json
{"title": "Updated Title", "is_archived": true}
```

Applies `title`, then `is_archived`, and answers the updated conversation, in the shape of the archive response below. An empty body answers 400 `invalid_arguments` ("send `title`, `is_archived` or both"); any other field answers 422 `invalid_arguments` with the message "Failed to deserialize the JSON body into the target type: unknown field `archived`, expected `title` or `is_archived` ..." (see [request bodies](#errors-status-codes-and-retries)).

### Archive Conversation
```
POST /api/conversations/{conversation_id}/archive
```

**Request:**
```json
{"is_archived":true}
```

**Response** (captured): the updated conversation.
```json
{"success":true,"data":{"id":"e104f3c9-…","session_id":"51963a14-…","title":"Sales analysis","created_at":"2026-10-22T18:50:10.649869292+00:00","updated_at":"2026-10-22T18:50:10.702766403+00:00","is_archived":true,"message_count":1,"last_message_preview":"Regress price on sqft"}}
```

### Get Messages
```
GET /api/conversations/{conversation_id}/messages
```

### Add Message
```
POST /api/conversations/{conversation_id}/messages
```

**Request:**
```json
{
  "role": "user",
  "content": "Continue the analysis"
}
```

`role` is `user`, `assistant` or `system` (400 `invalid_arguments` otherwise).

**Response** (201, captured):
```json
{"success":true,"data":{"id":"4ea7256f-…","conversation_id":"e104f3c9-…","role":"user","content":"Regress price on sqft","created_at":"2026-10-22T18:50:10.672294916+00:00"}}
```

### Delete Messages
```
DELETE /api/conversations/{conversation_id}/messages
```

**Response** (captured):
```json
{"success":true,"data":{"deleted_count":1}}
```

### Clear Messages
```
POST /api/conversations/{conversation_id}/messages/clear
```

Answers exactly as `DELETE /api/conversations/{conversation_id}/messages`, an alias kept for older clients.

**Response:**
```json
{"success":true,"data":{"deleted_count":10}}
```

### Delete a Message
```
DELETE /api/messages/{message_id}
```

Deletes one message and its tool calls in one transaction and recounts its conversation: `message_count`, and `last_message_preview` from the message now last (null when none is left). Answers 204; a message that does not exist, or that belongs to another session's conversation, answers 404 `not_found`. The web client's Retry deletes the stored prompt of an interrupted turn and the reply stored after it before it asks again, so a reloaded transcript (and the history the server sends to the model) holds the prompt once.

### Get Tool Calls of a Conversation
```
GET /api/conversations/{conversation_id}/tool-calls
```

### Get Tool Calls of a Message
```
GET /api/messages/{message_id}/tool-calls
```

Both answer a list of the stored tool calls, oldest first; a conversation without any answers an empty `data` list. Every id is a string, and `arguments` and `result` are JSON text as the tool received and answered it (`result` and `completed_at` are null until the call ends, `error` holds the error text of a failed call). A call made in the chat that returned images (a chart tool's PNG) also has `images`, a list of the base64 PNGs in the order the call returned them, so a client can show them again when it reopens the conversation; the field is absent when there are none. `image_svgs` lists the vector version (SVG) of each image, an empty string for an image without one; it is absent when no image has one. Images and vector versions count against `session_db_bytes` like the texts; one that is longer than `message_bytes`, or than what the session has left, is not stored (an image is never cut), and a vector version gives way to the images. They are never sent to the model:

```json
{"success":true,"data":[{"id":"9b1f0c2e-…","message_id":"4ea7256f-…","conversation_id":"e104f3c9-…","tool_name":"list_datasets","arguments":"{}","result":"No datasets currently loaded. Use the 'load_dataset' tool to load a data file.","error":null,"status":"success","started_at":"2026-10-22T18:50:11.021Z","completed_at":"2026-10-22T18:50:11.024Z","duration_ms":3}]}
```

### Delete Conversation
```
DELETE /api/conversations/{conversation_id}
```

Answers 204.

### Session Settings
```
GET /api/sessions/{session_id}/settings
PUT /api/sessions/{session_id}/settings
```

The path id is the caller. `PUT` takes any of `provider`, `model`, `temperature` and `max_tokens`. **Response** (after a `PUT` with `{"provider":"openai","model":"gpt-4o-mini"}`; `id` is the session id):

```json
{"success":true,"data":{"id":"51963a14-…","session_id":"51963a14-…","provider":"openai","model":"gpt-4o-mini","base_url":null,"temperature":0.7,"max_tokens":4096,"system_prompt":null,"updated_at":"2026-10-22T18:50:10.735301052Z"}}
```

### Database Health and Statistics
```
GET /api/db/health
GET /api/db/stats
```

`GET /api/db/stats` counts every session, conversation and message in the store, whoever owns them, and takes no session id. It is registered for Local and Authenticated servers only: an open public server answers it 404 with an empty body, whether or not the request names a session. `GET /api/db/health` exists in every mode.

**Responses** (captured, the second from a Local server):
```json
{"success":true,"data":{"healthy":true}}
```

```json
{"success":true,"data":{"session_count":1,"conversation_count":1,"message_count":1}}
```

---

## WebSocket (`/ws`)

```
GET /ws
```

A websocket for tool calls. It exists only when the server is built with the `websocket` feature, and in open public mode only with `P2A_ENABLE_WS` (`--enable-ws`). Messages are JSON objects with a `type` field.

| Direction | `type` | Fields |
|---|---|---|
| client → server | `auth` | `session_id` |
| client → server | `tool` | `id`, `name`, `args` |
| client → server | `chat` | `id`, `message`, `stream` (not implemented; answers an `error`) |
| client → server | `ping` | |
| server → client | `auth_result` | `success`, `error` (optional) |
| server → client | `tool_result` | `id`, `success`, `result` (the tool result, as in `POST /api/tools/{name}`) |
| server → client | `done` | `id` |
| server → client | `error` | `id`, `message`, `code` (optional) |
| server → client | `pong` | |

A connection authenticates once with `auth`; each `tool` message then runs under the same governor and request limits as `POST /api/tools/{name}`, and the session is looked up again for every call. An `error` carries a `code` when a tool message is refused: a governor or limit code from the table below (`unknown_tool`, `limit_exceeded`, `session_busy`, ...), or `session_not_found` / `session_expired` when the authenticated session has gone (`session_expired` when the call's own lookup finds the session past its TTL, `session_not_found` once it was deleted, evicted or removed by the expiry sweep, which keeps no record of it); a tool message sent before `auth` is answered `Not authenticated` without a code. Messages and frames are capped at the HTTP body cap (`P2A_MAX_HTTP_BODY_MB`). Every answer to a `tool` or `chat` message carries its `id`, which may be at most 256 bytes: a message with a longer one is refused before it runs, with an `error` whose `id` is `system` and whose `code` is `id_too_long`. That id also answers, without a code, a message that is not valid JSON or not one of the types above; its error gives the parser's message, which quotes the offending value; one longer than 256 bytes is cut to its first 160 bytes and its last 96 (where the parser says what it expected and where), around a note of how many bytes were left out. A `tool` message whose `args` do not deserialise is refused as `invalid_arguments` with the parser's message cut the same way. A tool's own error or result is not cut: it can quote an argument, such as a dataset or column name, in full, up to the `response_bytes` cap where one is set, its `error` copy included. An edge rate limiter counts the whole connection as one request.

A connection handles one message at a time, in the order they arrive, and keeps reading while it does. A close frame, or a connection that drops, cancels the tool call it is running, as a disconnect cancels `POST /api/tools/{name}`: work that checks its budget stops at its next checkpoint, and its audit entry has the outcome `cancelled`. Protocol pings and `ping` messages are answered at once, also while a call runs. Other messages wait their turn, at most 16 of them and at most the body cap in bytes together; one more is refused at once with an `error` whose `code` is `connection_busy` and whose message names the bound it met (the size bound by its variable, `P2A_MAX_HTTP_BODY_MB`), and can be sent again once the waiting messages are answered.

Captured exchange (`>` sent, `<` received):

```
> {"type": "tool", "id": "t0", "name": "list_datasets", "args": {}}
< {"type":"error","id":"t0","message":"Not authenticated. Send auth message first."}
> {"type": "auth", "session_id": "5dbee6be-…"}
< {"type":"auth_result","success":true}
> {"type": "ping"}
< {"type":"pong"}
> {"type": "tool", "id": "t1", "name": "no_such_tool", "args": {}}
< {"type":"error","id":"t1","message":"Unknown tool: no_such_tool","code":"unknown_tool"}
> {"type": "tool", "id": "t2", "name": "list_datasets", "args": {}}
< {"type":"tool_result","id":"t2","success":true,"result":{"success":true,"content":[{"type":"text","text":"No datasets currently loaded. Use the 'load_dataset' tool to load a data file."}]}}
< {"type":"done","id":"t2"}
```

---

## Health & System

### Health Check
```
GET /health
```

**Response** (captured, local server):
```json
{
  "status": "ok",
  "server": "p2a-mcp",
  "version": "0.5.0",
  "active_sessions": 0,
  "governor": {
    "in_flight": 0,
    "overdue": 0,
    "capacity": 12,
    "rss_bytes": 86958080,
    "memory_stuck": false,
    "healthy": true
  }
}
```

The `governor` object reports the tool calls running (`in_flight`), those past their deadline (`overdue`), the number of tool slots (`capacity`, `P2A_TOOL_CONCURRENCY`), the process RSS, and `memory_stuck` (below). In open public mode it leaves out `in_flight` and reports `rss_bytes` as `null` (captured, open public server):

```json
{
  "status": "ok",
  "server": "p2a-mcp",
  "version": "0.5.0",
  "active_sessions": 0,
  "governor": {
    "healthy": true,
    "overdue": 0,
    "capacity": 12,
    "rss_bytes": null,
    "memory_stuck": false
  }
}
```

The `server_stats` tool leaves out the process RSS, peak RSS and virtual size in the same mode and prints "Process memory: not reported in open public mode" in their place; it still reports the calling session's own datasets.

While every slot is held by work past its deadline, `/health` answers 503 with `"status": "degraded"` and `"healthy": false`. It does the same with `"memory_stuck": true` while the process stays above its memory soft limit with no call running within its deadline, after the server handed its freed heap memory back to the operating system: every tool call is then refused with `memory_pressure`, so no tool call will run to free it; only work detached past its deadline ending, or sessions being deleted or expiring, can bring the process back under the limit. A watchdog runs with `P2A_STUCK_EXIT_SECS` at 300 s in the hosted profile unless the variable is set (`0` turns it off), and in the other profiles only when it is set. It checks the health every 5 s, and the process exits (code 70) at the first check that finds either state has lasted that long since the first check that saw it, so the platform can restart it: between `P2A_STUCK_EXIT_SECS` and `P2A_STUCK_EXIT_SECS` plus 10 s after the state begins (which `/health` reports from that moment), 300 to 310 s in the hosted profile ([DEPLOYMENT.md](docs/guides/DEPLOYMENT.md#execution-governor), "Health and watchdog").

---

## Request/Response Types Reference

### Message (History Item)
```typescript
interface Message {
  role: "user" | "assistant" | "system" | "tool";
  content: string;
  tool_calls?: ToolCall[];       // assistant messages
  tool_results?: ToolResult[];   // tool messages, or an assistant message after its own tool_calls (interpret: false)
}
```

### ToolCall
```typescript
interface ToolCall {
  id: string;                    // call_<request>_<n> for calls the server ran
  name: string;                  // Tool name (e.g., "regression_ols")
  arguments: Record<string, any>; // Tool arguments
}
```

### ToolResult
```typescript
interface ToolResult {
  tool_call_id: string;          // References ToolCall.id
  content: string;               // Tool output/result
  is_error: boolean;             // Whether tool call failed
}
```

### ProviderConfig
```typescript
interface ProviderConfig {
  provider_type: "openai" | "anthropic" | "ollama";
  api_key?: string;              // Required unless the server may use its own key for this provider:
                                 // never in the hosted profile, and only when base_url is unset or
                                 // the provider's default endpoint
  base_url?: string;             // Custom base URL; must pass the server's LLM host allowlist
  model: string;                 // Model name (e.g., "gpt-4o-mini")
  temperature?: number;          // 0.0-2.0 (default: varies by provider)
  max_tokens?: number;           // Maximum output tokens
}
```

### LlmChatRequest
```typescript
interface LlmChatRequest {
  session_id: string;            // Session identifier
  message: string;               // User message
  provider?: ProviderConfig;     // LLM provider (uses env defaults if not provided)
  history?: Message[];           // Conversation history
  interpret: boolean;            // true (default): call the model again with the tool results; false: return the first round's calls and results
  conversation_id?: string;      // db builds: the session's conversation; its history is used and the reply stored
  retrieve_history: boolean;     // with conversation_id and an empty history: use the stored messages (default true)
  max_tool_iterations?: number;  // Model calls per request (default 25), clamped to the server's
                                 // llm_max_tool_iterations (25 hosted, 50 otherwise)
}
```

### StreamEvent (in SSE stream)
```typescript
type StreamEvent =
  | { type: "status"; message: string }
  | { type: "tool_start"; tool: string; arguments: Record<string, any> }
  | { type: "tool_end"; tool: string; elapsed_ms: number; result: string | null;
      status: "success" | "error" }   // "error": the call failed or the tool answered with an error result
  | { type: "tool_result"; tool: string; images: { data: string; mime_type: string; svg?: string }[] }
  | { type: "content"; text: string }
  | { type: "done"; message: Message }
  | { type: "error"; error: string; code?: string };   // code: as the JSON routes give the same refusal
```

---

## Errors, status codes and retries

An error response has this shape; `data` is absent, and `code` and `details` appear where the table below lists them:

```json
{"success": false, "error": "<plain-language message>", "code": "<code>", "details": {}}
```

| Status | `code` | Meaning |
|---|---|---|
| 400 | `unknown_tool` | no tool has this name |
| 400 | `invalid_provider` | an LLM route refused the provider configuration: a host the egress policy does not allow, or a missing key |
| 400 | `invalid_arguments` | malformed tool arguments (the parser's message, which quotes the offending value, is cut to its first 160 and last 96 bytes when it is longer than 256), `user_id`, message role, a missing or conflicting session id on the conversation routes, or a request body that is not JSON (422 for one that does not fit the route's request type, 415 without a JSON content type; same code and cut) |
| 401 | none | a token is configured and the request has none or a wrong one: plain-text body `missing or invalid bearer token` and `WWW-Authenticate: Bearer` |
| 404 | `not_found` | missing, or not owned by the caller's session, including a `conversation_id` the session does not own on `/api/llm/chat`. A route not registered in this mode answers 404 with an empty body; a session that is unknown when a request on `POST /api/tools/{name}` or `/api/llm/chat` starts answers 404 `not_found` "Session not found" (the stream route reports it as an SSE `error` event with that code); a session that goes while `/api/llm/chat` runs answers with a code (`session_not_found`, `session_expired`) |
| 404 | `session_not_found` | the session of a running chat (`/api/llm/chat`) or of an authenticated websocket was deleted, evicted or removed by the expiry sweep (the websocket sends it as the `code` of an `error` message) |
| 410 | `session_expired` | the session expired (session and conversation routes); a session that has expired when a request on `POST /api/tools/{name}` or `/api/llm/chat` starts answers 410 `session_expired` "Session expired" (the stream route reports it as an SSE `error` event with that code); a session that expires while `/api/llm/chat` runs answers 410 with `code` `session_expired`, and an authenticated websocket's `error` carries the same code when its own lookup finds the session expired (once the sweep has removed it, `session_not_found`) |
| 413 | `payload_too_large` | a message, title or settings string above `message_bytes`. A request body above `P2A_MAX_HTTP_BODY_MB` answers 413 with the plain-text body `length limit exceeded` and no `code`; one sent without a `Content-Length` is cut off at the cap and answers 413 with the plain-text body `Failed to buffer the request body: length limit exceeded`. In the hosted profile a JSON body may be at most 2 MiB (or the cap, when that is lower); a longer one within the cap answers 413 with that second body |
| 421 | `misdirected` | a local server received a request addressed to a host other than `localhost` or a loopback address |
| 422 | `limit_exceeded` | a request limit refused a parameter, the dataset's row count, a pivot's output shape (`pivot_columns`, `pivot_cells`) or the response size; `details {parameter, requested, limit}` |
| 422 | `quota_exceeded` | a session-data quota (datasets, cleaning-session checkpoints, spatial weights; the call's changes were undone) or a conversation-store bound |
| 429 | `session_busy` | the session's slot is taken: `Retry-After: 2` |
| 503 | `server_busy` | every tool slot is taken: `Retry-After: 5` |
| 503 | `memory_pressure` | the process is above its memory soft limit; before refusing a tool call, the server hands its freed heap memory back to the operating system, at most once every 10 s: `Retry-After: 15` |
| 503 | `capacity` | the session table is full: `Retry-After: 60` |
| 502 | `upstream_error` | the LLM provider answered with an error status, reported an error in its answer, ended its streamed answer before it was complete, or sent a response the server could not read |
| 503 | `provider_unavailable` | the LLM provider could not be reached; `GET /api/llm/models` when the default local Ollama endpoint is not enabled or does not answer |
| 504 | `upstream_timeout` | the LLM provider did not answer within `llm_timeout_secs` |
| 504 | `deadline_exceeded` | the tool call ran past the server's time limit; `details {limit_secs}` |
| 500 | `internal` | the tool panicked or the server failed; the session survives |

A JSON request body that a route cannot read answers in the JSON error shape with code `invalid_arguments`: 422 for a body that does not deserialize into the route's request type (a value of the wrong type, an unknown or missing field), 400 for malformed JSON, 415 without a JSON `Content-Type`. The `error` is the parser's message, cut as the websocket cuts it: one longer than 256 bytes keeps its first 160 bytes and its last 96 around a note of how many bytes were left out. A body above `P2A_MAX_HTTP_BODY_MB` (or the hosted 2 MiB parse limit) still answers 413 with the plain-text body `length limit exceeded` (or `Failed to buffer the request body: length limit exceeded`). Before v0.7.0 these refusals were axum's plain text with no `code`.

The LLM routes answer a refused provider configuration with 400 `invalid_provider`, a provider's error with 502 `upstream_error`, an unreachable provider with 503 `provider_unavailable` and a provider that did not answer in time with 504 `upstream_timeout`; the stream route sends the same codes in its `error` event. The provider's response body is never part of the error.

A limit refusal (captured, open public server):

```
HTTP/1.1 422 Unprocessable Entity
content-type: application/json

{"success":false,"error":"Parameter `n_boot` = 1000000 exceeds this server's limit of 10000 (replications) for `regression_bootstrap_cov`. Use a smaller value.","code":"limit_exceeded","details":{"parameter":"n_boot","requested":"1000000","limit":"10000"}}
```

- Clients should honour `Retry-After`; CORS exposes it to browser clients.
- In the LLM tool loop these refusals reach the model as the tool's error text (`is_error: true`), so it can retry with a smaller request.
- On the stdio transport a limit refusal is a JSON-RPC invalid-params error (-32602) whose `data.code` is `"limit_exceeded"`, with `parameter`, `requested` and `limit`.
- On the stdio transport a tool that panics is answered with a JSON-RPC internal error (-32603) whose `data.code` is `"internal"`, and the server goes on serving with its datasets.

**Successful status codes:**
- `200 OK` - Successful request
- `201 Created` - Resource created
- `204 No Content` - Session or conversation deleted

---

## Data Loading via Tools

Datasets are loaded with the `load_dataset` tool, called as any tool (**Request**, `POST /api/tools/load_dataset`):

```json
{
  "session_id": "51963a14-…",
  "arguments": {"path": "data.csv", "name": "my_data"}
}
```

The path resolves inside the server's data directory (per session in open public mode). In the hosted profile a file larger than `load_file_bytes` (64 MiB) is refused before it is parsed.

Missing values: `na_strings` (optional) lists the strings read as missing in a CSV file; the default is `["NA", ""]`, as R's `read.csv`. Unquoted empty fields are always missing, and `[]` keeps the text `NA` as a value. `na_strings` is refused for any file other than CSV (Parquet, Excel, Stata and SAS store missing values natively). `create_dataset` (`{"name", "csv_content"}`, inline CSV text) takes the same `na_strings`. In the hosted profile the list holds at most 32 markers of at most 64 bytes each (`na_markers`, `na_marker_bytes`).

```json
{
  "session_id": "51963a14-…",
  "arguments": {"path": "survey.csv", "name": "survey", "na_strings": ["NA", "", "."]}
}
```

Supported formats, by extension:
- CSV (`.csv`)
- Parquet (`.parquet`, `.pq`)
- Excel and OpenDocument spreadsheets (`.xlsx`, `.xls`, `.xlsb`, `.ods`)
- Stata (`.dta`)
- SAS (`.sas7bdat`)
- JSON Lines (`.jsonl`, `.ndjson`): one flat JSON object per line
- JSON records (`.json`): one array of flat JSON objects, the layout `export_dataset` writes

`upload_dataset` (base64 `content` and a `filename`) reads CSV, Parquet, JSON, JSON Lines, Stata and SAS files, and Excel workbooks on a server without dataset quotas. A CSV's separator (comma, semicolon or tab), decimal comma and encoding (UTF-8, UTF-16 with a byte-order mark, else Windows-1252) are recognised; the answer names them when they are not comma and UTF-8.

After loading, datasets are stored in the session and can be referenced by name in subsequent tool calls.

---

## Streaming Implementation Details

### Web (WASM) Implementation
- Uses Fetch API with streaming response body
- ReadableStream + BYOB reader for efficient memory usage
- Chunks accumulated in buffer and split by newlines
- Each `data: <JSON>` line parsed as StreamEvent

### Native Implementation
- Uses `reqwest` with streaming response
- Chunks accumulated in buffer, split by newlines
- SSE parser handles `data:` prefix and JSON deserialization

### SSE Parser
```rust
fn parse_sse_line(line: &str) -> Option<StreamEvent> {
    let line = line.trim();

    // Skip empty lines and comments
    if line.is_empty() || line.starts_with(':') {
        return None;
    }

    // Parse data lines
    if let Some(data) = line.strip_prefix("data: ") {
        serde_json::from_str::<StreamEvent>(data).ok()
    } else {
        None
    }
}
```

---

## Integration Notes for Evaluation

The paper's evaluation harness drives a loopback server without a token, which runs in local mode with no resource limits, so the endpoints it uses are unchanged: `POST /api/sessions`, `POST /api/tools/load_dataset`, `POST /api/llm/chat/stream` and `GET /health`. Responses only gain the optional `code` and `details` fields on errors and the `governor` object in `/health`. Against a server with `P2A_LIMITS=hosted`, tool calls can also answer 422, 429, 503 or 504.

### For Automated Testing
1. **Create session first**: `POST /api/sessions` → get `session_id`
2. **Prepare datasets**: Use `load_dataset` tool via `/api/llm/chat` or directly
3. **Stream chat**: `POST /api/llm/chat/stream` with `retrieve_history: true`
4. **Parse SSE events**: Listen for `tool_start`, `tool_end`, `content`, `done` events
5. **Extract results**: From `tool_end.result` or final message content

### Key Points for Scripting
- With the `db` feature, `conversation_id` makes both chat routes use the stored history (when `history` is empty and `retrieve_history` is true) and store the reply and its tool calls; the client stores the user's message (`POST /api/conversations/{id}/messages`).
- Tool-call ids are `call_<request>_<n>`; an `interpret: false` answer can be replayed as history as it is.
- **Tool calls** in assistant message are paired with tool results via matching `tool_call_id`
- **`is_error: false`** field is required in `ToolResult` for OpenAI compatibility
- **SSE stream ends** after `done` or `error` event

### Dataset Context
When making LLM requests, the backend automatically provides enhanced context about loaded datasets:
- Column names and data types
- Sample values (first 3 rows)
- Numeric ranges and statistics
- Null percentages
- Unique value counts for categoricals

This context is included in the system prompt to help the LLM make better decisions about which tools to call. It is bounded: at most `llm_context_bytes` (24,576 bytes in the hosted profile, 65,536 otherwise), 20 datasets and 60 columns per dataset.
