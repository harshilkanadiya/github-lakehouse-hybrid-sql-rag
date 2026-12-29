-- Contributor cohorts per repo: people grouped by the period (week by default, see
-- cohort_grain in dbt_project.yml) they were first seen contributing, then counted in each
-- later period. "First seen" is within the downloaded data window.
with activity as (
    select distinct
        repo_name,
        actor_login,
        cast(date_trunc('{{ var("cohort_grain") }}', event_at) as date) as activity_start
    from {{ ref('stg_events') }}
    where
        not actor_is_bot
        and event_type in ({{ quoted_list(var('contribution_event_types')) }})
),

first_seen as (
    select
        repo_name,
        actor_login,
        min(activity_start) as cohort_start
    from activity
    group by all
),

cohorts as (
    select
        activity.repo_name,
        first_seen.cohort_start,
        activity.activity_start,
        count(*) as active_contributors
    from activity
    inner join first_seen using (repo_name, actor_login)
    group by all
),

cohort_sizes as (
    select
        repo_name,
        cohort_start,
        active_contributors as cohort_size
    from cohorts
    where activity_start = cohort_start
)

select
    cohorts.repo_name || '|' || cohorts.cohort_start || '|' || cohorts.activity_start
        as retention_key,
    cohorts.repo_name,
    '{{ var("cohort_grain") }}' as cohort_grain,
    cohorts.cohort_start,
    cohorts.activity_start,
    date_diff(
        '{{ var("cohort_grain") }}', cohorts.cohort_start, cohorts.activity_start
    ) as periods_since_first,
    cohorts.active_contributors,
    cohort_sizes.cohort_size,
    round(cohorts.active_contributors / cohort_sizes.cohort_size, 4) as retention_rate
from cohorts
inner join cohort_sizes using (repo_name, cohort_start)
