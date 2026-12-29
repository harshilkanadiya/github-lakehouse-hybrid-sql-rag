-- One row per pull request event (opened, closed, reopened), with the PR as it was then.
with pr_events as (
    select
        event_id,
        repo_name,
        payload_action as action,
        event_at,
        json_extract(payload_json, '$.pull_request') as pr
    from {{ ref('stg_events') }}
    where event_type = 'PullRequestEvent'
)

select
    event_id,
    repo_name,
    cast(pr ->> 'number' as integer) as pr_number,
    repo_name || '#' || (pr ->> 'number') as pr_key,
    action,
    event_at,
    pr ->> 'title' as pr_title,
    pr ->> 'body' as pr_body,
    pr ->> 'state' as pr_state,
    coalesce(cast(pr ->> 'merged' as boolean), false) as is_merged,
    coalesce(cast(pr ->> 'draft' as boolean), false) as is_draft,
    {{ gh_ts("pr ->> 'created_at'") }} as pr_created_at,
    {{ gh_ts("pr ->> 'closed_at'") }} as pr_closed_at,
    {{ gh_ts("pr ->> 'merged_at'") }} as merged_at,
    pr -> 'user' ->> 'login' as author_login,
    {{ is_bot("pr -> 'user' ->> 'login'") }} as author_is_bot,
    cast(pr ->> 'additions' as integer) as additions,
    cast(pr ->> 'deletions' as integer) as deletions,
    cast(pr ->> 'changed_files' as integer) as changed_files,
    pr ->> 'html_url' as pr_url
from pr_events
