# Архитектура hellen-harness

## Назначение

`hellen-harness` — рантайм: создаёт сессию с ролью/политикой, ведёт чат-цикл
и пишет турны в archive storage. Он не является UI и не является летописью:
роль берётся из модели, факт — в archive storage, клиент — снаружи.

Границы:

- модель (`hellen-axis`) хранит `kind=role`/`kind=policy`;
- archive storage (`hellen.agent` / `ArchiveEngine` + `hellen-storage`) хранит сессию/турны/dyn;
- lease пока in-memory в `ArchiveSessionLog`;
- рантайм связывает их, но не импортирует внутренности;
- responder — сменный порт; первый — `EchoResponder`.

## Модули

| Модуль | Роль |
|---|---|
| `alpha` | DTO: `RoleSpec`, `PolicySpec`, `PolicyDecision`, `ChatRequest/Result`, ошибки |
| `beta` | правила: `RoleRepository`, `PolicyEngine`, `ApprovalRepository`, `SessionService` |
| `delta` | порты `ISessionLog`/`IResponder`, echo/command, резолвер |
| `epsilon` | независимые сервисы (каркас) |
| `gamma` | CLI |
| `iota` | `frame_id` |
| `mu` | версия и контракты axis/harness |
| `sigma` | журналирование |
| `zeta` | эксперименты (каркас) |
| `psi` | `AgentRuntime`, bootstrap, контракты |

## Роли и политики

`RoleRepository` дополняет схему модели осями из `ROLES.md` (не заменяет
пользовательские) и пишет `kind=role`:

`tool` (categorical multi), `model` (text), `max_depth` (measurable),
`interrupt` (categorical), `budget_turns`/`budget_tokens` (measurable),
`persona` (text, searchable), `cwd` (text), `role_version` (text),
`extends` (text).

`kind=policy`: `role` (text), `actor` (categorical), `allow`/`deny`
(categorical), `requires_approval` (categorical), те же бюджеты.

`PolicyEngine`:

- явный `deny` сильнее любого `allow`;
- нет правил — разрешено (`reason="no policy"`);
- бюджет — минимум из роли, политик и запроса;
- `requires_approval` поднимает `ApprovalRequiredError` (approval-flow —
  следующий срез).

## Сессия и чат

`SessionService.create_session`:

1. роль по `id`; нет — `RoleNotFoundError`;
2. policy-check; deny/approval — ошибка;
3. `Session(role=<address>, role_rev=<rev>, budget=decision.budget)`;
4. запись в archive storage.

`send`:

1. сессия, роль из адреса (`Address.parse`, fallback — строка);
2. policy-check и проверка бюджета турнов;
3. lease на сессию;
4. user-turn (parent — последний турн);
5. `frame_id` из сессии, роли/ревизии, user-turn и истории;
6. responder;
7. agent-turn с `frame_id`, parent — user-turn;
8. release lease в `finally`.

Падение responder'а оставляет user-turn и освобождает lease — это факт,
а не транзакция. Полная компенсация/эффекты — долг harness.

## Approvals

`ApprovalRepository` пишет `kind=approval`: `role`, `actor`, `cwd`, `project`,
`context_mode`, `status` (`pending/approved/denied/consumed`), `requested_at`,
`decided_at`, `decided_by`, `reason`.

Поток:

1. `create_session` при `requires_approval` ищет pending; если нет — создаёт
   и поднимает `ApprovalRequiredError` с `approval_id`;
2. HTTP отдаёт `409` с `approval_id`; UI/CLI показывает кнопку/команду;
3. approve/deny меняет статус; approve — только из pending;
4. повторный `create_session` с `approval_id` проверяет роль/cwd/проект/режим,
   создаёт сессию и переводит approval в `consumed`;
5. `send` approval не переспрашивает: сессия уже создана через gate.

Approval — данные модели, не UI-состояние; список доступен через
`GET /approvals`.

## Динамический контекст

`DynTurn` — выжимка одного статического турна. Запись append-only:
`write_dyn` создаёт новую запись с `supersedes`, старый турн не меняется.
`assemble_prompt` строит карту `static_turn_id → active dyn` **только для
author=AGENT**; fallback-выжимки archive storage игнорируются, чтобы не подменять
сырой текст усечённой копией.

Prompt-строка: `user [summary]: ...` вместо `user: ...`; остальные турны
остаются сырыми. `frame_id` считается по prompt, поэтому выжимка меняет
отпечаток.

`SessionService.write_summary` берёт lease, пишет dyn, отпускает. CLI:
`summary write/list`; HTTP: `POST .../turns/{turn}/summary`,
`GET .../summaries`.

`ContextSettings` (mode + `raw_tail`) живёт в модели (`kind=context_config`,
ревизии). `static` игнорирует dyn; `dynamic` использует agent-выжимки для
турнов старше последних `raw_tail`, хвост остаётся сырым. Переключение не
ретроактивно; выжимки сохраняются.

Prompt собирается по `line(turns)` — текущей линейной проекции, а не по
всем веткам. Это важно для регенераций/правок: в контекст не попадают
соседние ветки.

`LineState` (`kind=line_state`) хранит `tip`. `send`/`send_stream` берут
`line(turns, tip)`, после ответа ставят tip на agent-turn. `edit` создаёт
новую user-ветку с тем же родителем и сразу генерирует ответ; `regenerate`
создаёт новую agent-ветку под тем же user-turn. Обе операции append-only,
старые ветки остаются; tip переключается.

`line set` меняет tip без переписывания истории.

## Range summaries

`SummaryRepository` (`kind=summary`) хранит выжимку отдельно от турнов:
`turns`, `tip`, `line_hash`, `context_mode`, `frame_id`, `ratio`, `text`.
`RangeSummaryService`:

1. берёт текущую `line(tip)`;
2. требует непрерывный диапазон TurnId;
3. считает target chars/tokens из `ratio`;
4. строит prompt с `[[SELECTED START/END]]` и инструкцией;
5. вызывает responder, но **не** пишет turn;
6. сохраняет `Summary` со snapshot префикса до последнего выбранного turn.

`assemble_prompt` заменяет диапазон на `[range summary]`, если snapshot
совпадает с префиксом текущей линии; новые turn-ы после диапазона не
инвалидируют, смена ветки/правка — да. Range summary приоритетнее dyn.
Автоматический суммаризатор и UI-выбор диапазона — следующие.

## Usage и бюджет

`TokenUsage` (prompt/completion/total) идёт из responder'а:

- HTTP — `usage` в JSON и в финальном SSE-чанке;
- command — опциональное `usage` в JSON;
- echo — без usage.

`UsageRepository` пишет `kind=usage`: session, turn, токены, время. Перед
send/stream считается сумма по сессии; если `session.budget.tokens_in`
исчерпан — `BudgetExceededError`. После ответа usage записывается; один
турн может пересечь границу, следующий блокируется.

`ChatResult.usage` и SSE `done.usage` отдают цифры клиенту.

## Prompt и responder

`assemble_prompt` (beta) строит детерминированный текст: шапка роли
(адрес/ревизия, cwd/project, model/tools/max_depth, persona), активные пины,
эффекты (kind/path/undo), история турнов, текущий user-turn. Пины/эффекты
читаются из тех же session records (`active_pins`/`effects_from`).
`frame_id` включает prompt, а не только id.

`IResponder` — сменный порт:

- `EchoResponder` — `echo: <text>`, для тестов;
- `CommandResponder` — внешний процесс: JSON `{version, prompt, session,
  user, role, history}` в stdin, `{"text": "..."}` из stdout, timeout,
  stderr в `ResponderError`;
- `HttpResponder` — POST в OpenAI-совместимый `/chat/completions`: prompt
  одним user-сообщением, `model`, optional `Authorization: Bearer`,
  timeout; ответ `choices[0].message.content`, ошибки в `ResponderError`.

`serve --responder-command` и `--responder http` собирают адаптер через
`AgentResolver`; CLI не импортирует `_internal`. Команда/URL — конфиг и
считаются доверенными; ключ не логируется.

## `frame_id`

`sha256:` от канонического JSON: версия, сессия, роль, `role_rev`,
id/текст user-turn, ids истории и **prompt** (включая пины/эффекты). Это
первый срез: голова/окно/байт-стабильность — долг harness ADR о
`frame_id`.

## CLI

`role add|list`, `policy add`, `session create|list`, `chat`, `history`,
`serve`. CLI не собирает рантайм сам: `psi.bootstrap.run` передаёт фабрику,
поэтому `gamma` не импортирует `psi.bootstrap`.

## Стриминг

`IStreamingResponder` — необязательный порт: `stream(request)` отдаёт
`AsyncIterator[str]`. `SessionService.send_stream`:

1. lease;
2. user-turn; prompt/`frame_id`;
3. `user` → `delta*`;
4. agent-turn; `done`; release в `finally`.

`send` — обычный запрос/ответ (non-SSE), `send_stream` — SSE. Echo режет
ответ на куски; `HttpResponder.stream` читает OpenAI SSE (`stream: true`,
`delta.content`, `[DONE]`) через поток/очередь; `CommandResponder` отдаёт
один кусок.

SSE endpoint: `POST /api/v1/agent/sessions/{id}/messages/stream`,
`Content-Type: text/event-stream`, события `data: {type, ...}`.

## HTTP

`AgentApi` — над портом `IAgentRuntime`, без импорта `AgentRuntime`.
Маршруты:

- `GET /api/v1/agent/health`;
- `GET /api/v1/agent/sessions`;
- `POST /api/v1/agent/sessions` (`role`, `cwd`, optional project/mode/budgets/
  `approval_id`);
- `GET /api/v1/agent/sessions/{id}/turns`;
- `POST /api/v1/agent/sessions/{id}/messages` (`{"text": "..."}`);
- `GET /api/v1/agent/roles`;
- `GET /api/v1/agent/approvals`;
- `POST /api/v1/agent/approvals/{id}/approve|deny`.

Заголовок `X-Agent-Api: 1` обязателен; если задан токен, нужен
`Authorization: Bearer <token>` (health открыт). Ошибки: 401 unauthorized,
429 rate_limited, 400 bad request, 403
policy_denied, 404 session/role_not_found, 409 approval_required/
budget_exceeded. `http_server` запускает `asyncio.run` на запрос; runtime не
держит loop-bound ресурсов. POST ограничен 1 МиБ; всё остальное — 405.
Сервер без токена слушает только loopback; `host` не-loopback без токена —
`ValueError`. Токен задаётся `--token`/`HELLEN_HARNESS_TOKEN`; лимит —
`--rate-limit` (60/min, fixed window per client IP, 429).

## Дальше

- ACP responder; HTTP SSE и usage уже есть, command — один кусок.
- Автоматический суммаризатор и окно «свежие сырые + старые выжимки».
- Range summaries/сжатие диапазона; точный pre-count токенов.
- Бюджеты токенов (`usage`), полный контекст из archive storage, scopes/roles
  токена, persistent rate-limit.
- Approval на каждый send/опасное действие, а не только на создание сессии.
- Сборка контекста/`frame_id` в archive storage, привязки, выжимки диапазона.
