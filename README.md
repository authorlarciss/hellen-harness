# hellen-harness

Рантайм Hellenic: роли и политики как данные модели, сессии с адресом роли
и `role_rev`, чат-цикл из двух турнов. Первый срез доказывает цикл
**echo-responder'ом**: без сети, модели и внешних ключей.

## Запуск

```bash
uv sync --extra dev
python -m hellen_harness.main --ledger-root .hellen/ledger --model-root .hellen/model \
  role add --id role-dev --model echo --tool shell --budget-turns 5 --persona "dev"
python -m hellen_harness.main --ledger-root .hellen/ledger --model-root .hellen/model \
  session create --role role-dev --cwd /work
python -m hellen_harness.main --ledger-root .hellen/ledger --model-root .hellen/model \
  chat --session <id> "hello"
```

Ответ:

```
user: hello
agent: echo: hello
frame: sha256:...
```

`--version` работает без рантайма.

HTTP для `AgentPanel`:

```bash
HELLEN_HARNESS_TOKEN=secret \
python -m hellen_harness.main --ledger-root .hellen/ledger --model-root .hellen/model \
  serve --port 8767

# внешний responder вместо echo
python -m hellen_harness.main ... serve --responder-command "python my_responder.py"

# OpenAI-совместимый HTTP
HELLEN_HARNESS_MODEL_KEY=... \
python -m hellen_harness.main ... serve --responder http \
  --responder-url https://api.example/v1/chat/completions \
  --responder-model my-model
```

Без токена сервер слушает только loopback. Токен также можно передать
`--token`; лимит — `--rate-limit` (60 req/min на клиента).

`--responder-command` получает JSON в stdin:

```json
{"version":1,"prompt":"HELLEN CONTEXT v1\n...","session":"s_...","user":{"id":"t_...","text":"hello"},"role":{"id":"role-dev","address":"hellen://axis/entity/role-dev"},"history":[]}
```

и обязан вернуть `{"text": "..."}`. Промпт детерминирован: роль, персона,
инструменты, активные пины, эффекты, история, текущий турн; `frame_id`
считается по нему.

CLI approvals:

```bash
python -m hellen_harness.main ... approval list
python -m hellen_harness.main ... approval approve --id approval_...
python -m hellen_harness.main ... session create --role role-dev --cwd /work --approval approval_...
```

`GET /api/v1/agent/sessions`, `POST /api/v1/agent/sessions` (role/cwd,
optional `approval_id`), `GET /api/v1/agent/sessions/{id}/turns`,
`POST /api/v1/agent/sessions/{id}/messages`, `GET /api/v1/agent/roles`,
`GET /api/v1/agent/approvals`,
`POST /api/v1/agent/approvals/{id}/approve|deny`,
`POST /api/v1/agent/sessions/{id}/messages/stream` (SSE),
`GET /api/v1/agent/health` (открыт); остальные — `X-Agent-Api: 1` и
`Authorization: Bearer <token>`, если токен задан. Rate-limit — 429.

## Динамический контекст

Статическая история не затирается: каждый турн остаётся в archive storage. Агент
может записать **выжимку турна** (`DynTurn`) — новую запись с `supersedes`,
а не правку старой. На следующем шаге prompt берёт `[summary]` вместо
исходного текста этого турна; остальные турны остаются как есть.
Fallback-выжимка archive storage (1:1) для prompt не используется — пока
agent-выжимки нет, виден исходный турн.

```bash
python -m hellen_harness.main ... summary write --session <s> --turn <t> --text "кратко"
python -m hellen_harness.main ... summary list --session <s>
```

HTTP: `POST /api/v1/agent/sessions/{id}/turns/{turn}/summary`,
`GET /api/v1/agent/sessions/{id}/summaries`.

Режим и окно:

```bash
context get  --session <s>
context set  --session <s> --mode dynamic --raw-tail 6
context set  --session <s> --mode static

line get     --session <s>
line set     --session <s> --tip <turn>
edit         --session <s> --turn <user_turn> --text "new"
regenerate   --session <s> --turn <agent_turn>
range-summary create --session <s> --turns <id,id> --ratio 0.3
range-summary list   --session <s>
```

- `dynamic`: старые турны — agent-выжимки, последние `raw_tail` — сырые;
- `static`: всё сырое, выжимки игнорируются;
- переключение не ретроактивно: выжимки сохраняются, меняется только
  сборка prompt;
- prompt берёт **текущую линию** `line(tip)`, а не все ветки;
- `edit` создаёт новую user-ветку с ответом, `regenerate` — новую
  agent-ветку; старые турны остаются;
- `line set` переключает tip, не переписывая историю.

Range summary: выбранный непрерывный диапазон в текущей линии сжимается
отдельным вызовом; turn не пишется, результат — `Summary` с snapshot.
Prompt заменяет диапазон на `[range summary]`. Автоматического
суммаризатора и UI-выбора пока нет.

## Что умеет

- `kind=role`/`kind=policy` в модели: схема осей, провенанс, ревизии;
- политика: явный deny сильнее allow, бюджет — минимум роли/политики/запроса;
- approvals: `requires_approval` создаёт `kind=approval`; `409` отдаёт
  `approval_id`, после approve сессия создаётся с этим id;
- usage: `kind=usage` пишет prompt/completion/total по турнам; бюджет
  `tokens_in` проверяется перед send/stream и суммируется по сессии;
- сессия: `role` — адрес `hellen://axis/entity/<id>`, `role_rev` — снимок;
- чат: user-turn → prompt/`frame_id` → agent-turn; usage пишется в модель;
  в dynamic-сессии archive storage пишет fallback-выжимку;
- стриминг: SSE `user` → `delta*` → `done`; lease держится до `done`;
- lease: запись только держателем, освобождается после цикла;
- CLI: роли, политики, сессии, чат, история;
- HTTP API для `AgentPanel`: сессии (list/create), история, send, роли,
  approvals; POST — только runtime, архив не пишется.

## Границы

- HTTP: Bearer-токен (опционально для loopback, обязателен для non-loopback),
  rate-limit 60/min; POST только к runtime.
- Responder — `EchoResponder`, `CommandResponder` (внешний процесс) или
  `HttpResponder` (OpenAI-совместимый `/chat/completions`); рантайм не знает
  провайдера.
- `frame_id` — первый срез (prompt из роли, пинов, эффектов, истории и
  турна); per-turn выжимки и текущая линия уже входят, range summaries —
  следующий слой.
- Нет policy по умолчанию: если правил нет — роль разрешена. Явный deny
  запрещает; approval действует только при создании сессии, `send` его не
  переспрашивает.
- Нет бюджета токенов на входе: лимит токенов хранится, но responder его не
  считает.

## Проверки

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy .
uv run pytest
PATH="$PWD/.venv/bin:$HOME/Projects/Hellenic/hellen-omicron/.venv/bin:$PATH" hellen check .
```

`hellen check .` — 7/7; тесты покрывают роли/политики, сессию, lease-цикл,
`frame_id`, CLI-поток и персистентность модели.
