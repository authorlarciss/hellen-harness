# ADR-0007: HTTP/OpenAI-совместимый responder

**Статус:** принято
**Дата:** 2026-12-08

## Контекст

`CommandResponder` доказал шов, но типовой провайдер — HTTP-модель с
`/chat/completions`. Нужен адаптер без встраивания SDK и без привязки
рантайма к одному вендору.

## Решение

1. **`HttpResponder`** — POST на заданный URL, тело OpenAI-совместимое:
   `model`, `messages=[{"role":"user","content": prompt}]`.
2. **Ключ — конфиг:** `--responder-key`/`HELLEN_HARNESS_MODEL_KEY`; уходит
   `Authorization: Bearer`, не логируется.
3. **Ответ:** `choices[0].message.content` (строка или список text-частей);
   пусто/битый JSON/HTTP-ошибка → `ResponderError`.
4. **CLI:** `serve --responder http --responder-url ... --responder-model ...`;
   URL/модель обязательны, конфликт с `--responder-command` — ошибка.
5. **Prompt уже собран** ролью/историей; адаптер не добавляет второй
   system-слой и не меняет контекст.
6. **`usage` пока не сохраняется**; бюджеты токенов — следующий слой.
7. **Без SDK:** stdlib `urllib`, один POST на турн, timeout.

## Альтернативы

- **SDK провайдера.** Отклонено: зависимость, версии, ключи в коде.
- **Сразу стриминг.** Отклонено: сначала доказать request/response;
  SSE — следующий слой.
- **Провайдер-специфичные поля.** Отклонено: только базовый
  OpenAI-совместимый контракт; расширения — через command-шов.

## Последствия

- (+) Любой OpenAI-совместимый endpoint без изменения ядра.
- (+) Тесты с фейковым HTTP-сервером, без сети/ключей.
- (+) Ключ отделён от кода и UI.
- (−) Нет стриминга и usage/бюджетов.
- (−) Один user-message; сложные tool-calls/мультимодальность — позже.
- (−) URL/ключ — доверенный конфиг; TLS обязателен вне loopback.

## Проверка

- `tau/delta/test_http_responder.py` — prompt/model/auth, 500, битый JSON.
- E2E UI → runtime с `HttpResponder` → `model:hello`.
- `hellen check .`.
