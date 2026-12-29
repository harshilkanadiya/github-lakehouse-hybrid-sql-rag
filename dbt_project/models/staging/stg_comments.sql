-- One row per comment on an issue or pull request (IssueCommentEvent, action = created).
with comment_events as (
    select
        event_id,
        repo_name,
        event_at,
        json_extract(payload_json, '$.issue') as issue,
        json_extract(payload_json, '$.comment') as comment
    from {{ ref('stg_events') }}
    where event_type = 'IssueCommentEvent' and payload_action = 'created'
)

select
    event_id,
    cast(comment ->> 'id' as bigint) as comment_id,
    repo_name,
    cast(issue ->> 'number' as integer) as issue_number,
    repo_name || '#' || (issue ->> 'number') as issue_key,
    json_extract(issue, '$.pull_request') is not null as is_pull_request,
    comment -> 'user' ->> 'login' as commenter_login,
    {{ is_bot("comment -> 'user' ->> 'login'") }} as commenter_is_bot,
    coalesce(comment ->> 'body', '') as comment_body,
    coalesce({{ gh_ts("comment ->> 'created_at'") }}, event_at) as comment_created_at,
    comment ->> 'html_url' as comment_url
from comment_events
