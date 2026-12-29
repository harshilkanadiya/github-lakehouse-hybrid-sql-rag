-- One row per submitted pull request review (approve, comment, request changes).
-- GitHub sometimes emits the same review twice under two event ids a second apart, so the
-- review id (not the event id) is de-duplicated here.
with review_events as (
    select
        event_id,
        repo_name,
        event_at,
        json_extract(payload_json, '$.review') as review,
        json_extract(payload_json, '$.pull_request') as pr
    from {{ ref('stg_events') }}
    where event_type = 'PullRequestReviewEvent'
)

select
    event_id,
    cast(review ->> 'id' as bigint) as review_id,
    repo_name,
    cast(pr ->> 'number' as integer) as pr_number,
    repo_name || '#' || (pr ->> 'number') as pr_key,
    review -> 'user' ->> 'login' as reviewer_login,
    {{ is_bot("review -> 'user' ->> 'login'") }} as reviewer_is_bot,
    lower(review ->> 'state') as review_state,
    coalesce({{ gh_ts("review ->> 'submitted_at'") }}, event_at) as submitted_at,
    pr -> 'user' ->> 'login' as pr_author_login,
    {{ gh_ts("pr ->> 'created_at'") }} as pr_created_at
from review_events
qualify row_number() over (partition by review_id order by event_at, event_id) = 1
