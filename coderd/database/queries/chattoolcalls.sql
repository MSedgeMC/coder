-- name: DispatchChatToolCall :one
WITH fence AS (
    SELECT id
    FROM chats
    WHERE id = @chat_id::uuid
      AND status = 'running'
      AND NOT archived
      AND runner_id = @runner_id::uuid
      AND history_version = @history_version::bigint
    FOR SHARE
),
inserted AS (
    INSERT INTO chat_tool_calls (
        id, chat_id, message_id, tool_name, status, recovery_class,
        dispatched_at, deadline_at, started_at
    )
    SELECT
        @id::uuid,
        fence.id,
        @message_id::bigint,
        @tool_name::text,
        'dispatched'::chat_tool_call_status,
        @recovery_class::text,
        statement_timestamp(),
        statement_timestamp() + (@budget_ms::bigint || ' ms')::interval,
        @started_at::timestamptz
    FROM fence
    ON CONFLICT (id) DO NOTHING
    RETURNING
        id, chat_id, message_id, tool_name, status, recovery_class,
        dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at,
        true AS inserted
),
resumed AS (
    UPDATE chat_tool_calls ctc
    SET
        started_at = @started_at::timestamptz,
        updated_at = statement_timestamp()
    FROM fence
    WHERE ctc.id = @id::uuid
      AND ctc.chat_id = fence.id
      AND ctc.status = 'dispatched'
      AND ctc.recovery_class <> 'at_most_once'
      AND ctc.deadline_at > statement_timestamp()
      AND NOT EXISTS (SELECT 1 FROM inserted)
    RETURNING
        ctc.id, ctc.chat_id, ctc.message_id, ctc.tool_name, ctc.status, ctc.recovery_class,
        ctc.dispatched_at, ctc.deadline_at, ctc.started_at, ctc.completed_at, ctc.state, ctc.result, ctc.updated_at,
        false AS inserted
),
existing AS (
    SELECT
        ctc.id, ctc.chat_id, ctc.message_id, ctc.tool_name, ctc.status, ctc.recovery_class,
        ctc.dispatched_at, ctc.deadline_at, ctc.started_at, ctc.completed_at, ctc.state, ctc.result, ctc.updated_at,
        false AS inserted
    FROM chat_tool_calls ctc
    INNER JOIN fence ON ctc.chat_id = fence.id
    WHERE ctc.id = @id::uuid
      AND NOT EXISTS (SELECT 1 FROM inserted)
      AND NOT EXISTS (SELECT 1 FROM resumed)
)
SELECT
    id, chat_id, message_id, tool_name, status, recovery_class,
    dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at,
    inserted,
    statement_timestamp()::timestamptz AS db_now
FROM inserted
UNION ALL
SELECT
    id, chat_id, message_id, tool_name, status, recovery_class,
    dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at,
    inserted,
    statement_timestamp()::timestamptz AS db_now
FROM resumed
UNION ALL
SELECT
    id, chat_id, message_id, tool_name, status, recovery_class,
    dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at,
    inserted,
    statement_timestamp()::timestamptz AS db_now
FROM existing;

-- name: GetChatToolCallByID :one
SELECT
    id, chat_id, message_id, tool_name, status, recovery_class,
    dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at,
    statement_timestamp()::timestamptz AS db_now
FROM chat_tool_calls
WHERE id = @id::uuid;

-- name: GetChatToolCallsByMessage :many
SELECT
    id, chat_id, message_id, tool_name, status, recovery_class,
    dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at
FROM chat_tool_calls
WHERE chat_id = @chat_id::uuid
  AND message_id = @message_id::bigint;

-- name: CompleteChatToolCall :execrows
UPDATE chat_tool_calls
SET
    status = @status::chat_tool_call_status,
    result = @result::jsonb,
    started_at = @started_at::timestamptz,
    completed_at = @completed_at::timestamptz,
    updated_at = statement_timestamp()
WHERE id = @id::uuid
  AND status = 'dispatched';

-- name: CommitChatToolCallsByMessage :exec
UPDATE chat_tool_calls
SET
    status = 'committed',
    result = NULL,
    state = NULL,
    updated_at = statement_timestamp()
WHERE chat_id = @chat_id::uuid
  AND message_id = @message_id::bigint
  AND status IN ('dispatched', 'completed', 'expired');

-- name: ClaimCompletedChatToolCallsByMessage :many
WITH locked AS (
    SELECT
        id, chat_id, message_id, tool_name, status, recovery_class,
        dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at
    FROM chat_tool_calls
    WHERE chat_id = @chat_id::uuid
      AND message_id = @message_id::bigint
      AND status IN ('dispatched', 'completed', 'expired')
    FOR UPDATE
),
claimed AS (
    SELECT
        id, chat_id, message_id, tool_name, status, recovery_class,
        dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at
    FROM locked
    WHERE status IN ('completed', 'expired')
),
updated AS (
    UPDATE chat_tool_calls
    SET
        status = 'committed',
        result = NULL,
        state = NULL,
        updated_at = statement_timestamp()
    FROM claimed
    WHERE chat_tool_calls.id = claimed.id
)
SELECT
    id, chat_id, message_id, tool_name, status, recovery_class,
    dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at
FROM claimed;

-- name: UpsertCanceledChatToolCalls :exec
INSERT INTO chat_tool_calls (
    id, chat_id, message_id, tool_name, status, recovery_class,
    dispatched_at, deadline_at, started_at
)
SELECT
    unnest(@ids::uuid[]),
    @chat_id::uuid,
    @message_id::bigint,
    unnest(@tool_names::text[]),
    'canceled'::chat_tool_call_status,
    'canceled',
    statement_timestamp(),
    statement_timestamp(),
    @canceled_at::timestamptz
ON CONFLICT (id) DO UPDATE
SET
    status = 'canceled',
    result = NULL,
    state = NULL,
    updated_at = statement_timestamp()
WHERE chat_tool_calls.status = 'dispatched'
  AND chat_tool_calls.chat_id = @chat_id::uuid
  AND chat_tool_calls.message_id = @message_id::bigint;

-- name: CancelChatToolCallsForChatAfterMessage :exec
UPDATE chat_tool_calls
SET
    status = 'canceled',
    result = NULL,
    state = NULL,
    updated_at = statement_timestamp()
WHERE chat_id = @chat_id::uuid
  AND message_id >= @min_message_id::bigint
  AND status IN ('dispatched', 'completed', 'expired');

-- name: DeleteOldTerminalChatToolCalls :execrows
WITH deletable AS (
    SELECT id
    FROM chat_tool_calls
    WHERE status IN ('committed', 'canceled')
      AND updated_at < @before_time::timestamptz
    ORDER BY updated_at ASC
    LIMIT @limit_count::int
)
DELETE FROM chat_tool_calls
USING deletable
WHERE chat_tool_calls.id = deletable.id;
