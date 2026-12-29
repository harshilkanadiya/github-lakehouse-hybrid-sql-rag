-- Every observation of an issue's state: each IssuesEvent and IssueCommentEvent carries the
-- full issue object as it was at that moment. Pull requests are excluded (see stg_prs).
with issue_events as (
    select
        event_id,
        repo_name,
        event_type,
        payload_action as action,
        event_at,
        json_extract(payload_json, '$.issue') as issue
    from {{ ref('stg_events') }}
    where event_type in ('IssuesEvent', 'IssueCommentEvent')
),

parsed as (
    select
        event_id,
        repo_name,
        event_type,
        action,
        event_at,
        cast(issue ->> 'number' as integer) as issue_number,
        issue ->> 'title' as issue_title,
        issue ->> 'body' as issue_body,
        issue ->> 'state' as issue_state,
        issue ->> 'state_reason' as state_reason,
        {{ gh_ts("issue ->> 'created_at'") }} as issue_created_at,
        {{ gh_ts("issue ->> 'closed_at'") }} as issue_closed_at,
        issue -> 'user' ->> 'login' as author_login,
        issue -> 'assignee' ->> 'login' as assignee_login,
        coalesce(
            cast(json_extract_string(issue, '$.labels[*].name') as varchar []), []
        ) as label_names,
        cast(issue ->> 'comments' as integer) as comment_count,
        issue ->> 'html_url' as issue_url,
        json_extract(issue, '$.pull_request') is not null as is_pull_request
    from issue_events
)

select
    event_id,
    repo_name,
    issue_number,
    repo_name || '#' || issue_number as issue_key,
    event_type,
    action,
    event_at,
    issue_title,
    issue_body,
    issue_state,
    state_reason,
    issue_created_at,
    issue_closed_at,
    author_login,
    assignee_login,
    label_names,
    {{ has_bug_label('label_names') }} as is_bug,
    comment_count,
    issue_url
from parsed
where not is_pull_request
-- GitHub occasionally emits one action twice under two event ids: keep one per second.
qualify
    row_number() over (
        partition by repo_name, issue_number, event_type, action, date_trunc('second', event_at)
        order by event_id
    ) = 1
