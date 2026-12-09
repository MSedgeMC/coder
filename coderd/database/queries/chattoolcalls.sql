-- name: DispatchChatToolCall :one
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
FROM (
    SELECT id
    FROM chats
    WHERE id = @chat_id::uuid
      AND status = 'running'
      AND NOT archived
      AND runner_id = @runner_id::uuid
      AND history_version = @history_version::bigint
    FOR SHARE
) AS fence
ON CONFLICT (id) DO NOTHING
RETURNING
    id, chat_id, message_id, tool_name, status, recovery_class,
    dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at,
    statement_timestamp()::timestamptz AS db_now;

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
WITH claimed AS (
    SELECT
        id, chat_id, message_id, tool_name, status, recovery_class,
        dispatched_at, deadline_at, started_at, completed_at, state, result, updated_at
    FROM chat_tool_calls
    WHERE chat_id = @chat_id::uuid
      AND message_id = @message_id::bigint
      AND status IN ('completed', 'expired')
    FOR UPDATE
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
WHERE chat_tool_calls.status = 'dispatched';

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
