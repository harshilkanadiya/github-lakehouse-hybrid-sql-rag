-- Daily health per repo: issues, bugs, PRs, comments, contributors, rolling 7-day trends and a
-- bug-spike z-score (today vs the previous 7 days). Incremental: each run recomputes the last
-- 8 days, because their rolling windows can change when a new day arrives.
{{
    config(
        materialized='incremental',
        unique_key='health_key',
        incremental_strategy='delete+insert',
        on_schema_change='fail'
    )
}}

with bounds as (
    select
        min(event_date) as first_day,
        max(event_date) as last_day
    from {{ ref('stg_events') }}
),

-- One row per repo per day, so quiet days count as 0 and rolling windows stay correct.
grid as (
    select
        repos.repo_name,
        cast(spine.day_start as date) as event_date
    from {{ ref('dim_target_repos') }} as repos
    cross join bounds
    cross join
        range(bounds.first_day, bounds.last_day + interval 1 day, interval 1 day)
            as spine (day_start)
),

issue_counts as (
    select
        repo_name,
        cast(event_at as date) as event_date,
        count(*) filter (where action = 'opened') as issues_opened,
        count(*) filter (where action = 'closed') as issues_closed,
        count(*) filter (where action = 'opened' and is_bug) as bugs_opened,
        count(*) filter (where action = 'closed' and is_bug) as bugs_closed
    from {{ ref('stg_issues') }}
    where event_type = 'IssuesEvent'
    group by all
),

pr_counts as (
    select
        repo_name,
        cast(event_at as date) as event_date,
        count(*) filter (where action = 'opened') as prs_opened,
        count(*) filter (where action = 'closed' and is_merged) as prs_merged
    from {{ ref('stg_prs') }}
    group by all
),

comment_counts as (
    select
        repo_name,
        cast(comment_created_at as date) as event_date,
        count(*) as comments
    from {{ ref('stg_comments') }}
    group by all
),

activity as (
    select
        repo_name,
        event_date,
        count(*) as events_total,
        count(distinct actor_id) filter (
            where not actor_is_bot
            and event_type in ({{ quoted_list(var('contribution_event_types')) }})
        ) as active_contributors
    from {{ ref('stg_events') }}
    group by all
),

daily as (
    select
        grid.repo_name,
        grid.event_date,
        coalesce(activity.events_total, 0) as events_total,
        coalesce(activity.active_contributors, 0) as active_contributors,
        coalesce(issue_counts.issues_opened, 0) as issues_opened,
        coalesce(issue_counts.issues_closed, 0) as issues_closed,
        coalesce(issue_counts.bugs_opened, 0) as bugs_opened,
        coalesce(issue_counts.bugs_closed, 0) as bugs_closed,
        coalesce(pr_counts.prs_opened, 0) as prs_opened,
        coalesce(pr_counts.prs_merged, 0) as prs_merged,
        coalesce(comment_counts.comments, 0) as comments
    from grid
    left join activity using (repo_name, event_date)
    left join issue_counts using (repo_name, event_date)
    left join pr_counts using (repo_name, event_date)
    left join comment_counts using (repo_name, event_date)
),

windowed as (
    select
        *,
        avg(bugs_opened) over last_7_days as bugs_opened_7d_avg,
        sum(bugs_opened - bugs_closed) over last_7_days as net_new_bugs_7d,
        avg(prs_merged) over last_7_days as prs_merged_7d_avg,
        avg(bugs_opened) over previous_7_days as bugs_opened_prev_7d_avg,
        stddev_samp(bugs_opened) over previous_7_days as bugs_opened_prev_7d_stddev,
        count(*) over previous_7_days as previous_days_available
    from daily
    window
        last_7_days as (
            partition by repo_name order by event_date rows between 6 preceding and current row
        ),
        previous_7_days as (
            partition by repo_name order by event_date rows between 7 preceding and 1 preceding
        )
),

-- On incremental runs, re-build the last 8 days already in the table: their 7-day windows
-- may have changed now that a new day has arrived.
incremental_cutoff as (
    {% if is_incremental() %}
        select max(event_date) - interval 7 day as recompute_from from {{ this }}
    {% else %}
        select cast(null as date) as recompute_from
    {% endif %}
)

select
    repo_name || '|' || event_date as health_key,
    repo_name,
    event_date,
    events_total,
    active_contributors,
    issues_opened,
    issues_closed,
    bugs_opened,
    bugs_closed,
    prs_opened,
    prs_merged,
    comments,
    round(bugs_opened_7d_avg, 3) as bugs_opened_7d_avg,
    net_new_bugs_7d,
    round(prs_merged_7d_avg, 3) as prs_merged_7d_avg,
    -- How unusual today's bug count is versus the previous 7 days (null until 2+ prior days).
    case
        when previous_days_available >= 2
            then round(
                    (bugs_opened - bugs_opened_prev_7d_avg)
                    / nullif(bugs_opened_prev_7d_stddev, 0),
                    3
                )
    end as bug_spike_zscore
from windowed
{% if is_incremental() %}
    where event_date >= (select incremental_cutoff.recompute_from from incremental_cutoff)
{% endif %}
