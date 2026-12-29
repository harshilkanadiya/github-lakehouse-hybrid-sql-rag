{#
    SCD Type 2 history of each issue's state (open/closed, assignee, labels, bug flag).

    Uses the timestamp strategy on the moment the state last CHANGED (not the run time), so a
    day-by-day backfill (`make snapshot-backfill`) records when each change really happened.
    The check strategy would stamp every change with the run time instead, which is wrong for
    historical backfills.
#}
{% snapshot snap_issue_states %}

{{
    config(
        unique_key='issue_key',
        strategy='timestamp',
        updated_at='state_changed_at',
    )
}}

with observations as (
    select
        *,
        issue_state
        || '|' || coalesce(assignee_login, '')
        || '|' || is_bug
        || '|' || array_to_string(list_sort(label_names), ',') as state_signature
    from {{ ref('stg_issues') }}
    {% if var('as_of_date') %}
        where event_at < cast('{{ var("as_of_date") }}' as date) + interval 1 day
    {% endif %}
),

changes as (
    select *
    from observations
    qualify
        lag(state_signature) over (partition by issue_key order by event_at, event_id)
        is distinct from state_signature
)

select
    issue_key,
    repo_name,
    issue_number,
    issue_title,
    issue_state,
    state_reason,
    assignee_login,
    label_names,
    is_bug,
    event_at as state_changed_at
from changes
qualify row_number() over (partition by issue_key order by event_at desc, event_id desc) = 1

{% endsnapshot %}
