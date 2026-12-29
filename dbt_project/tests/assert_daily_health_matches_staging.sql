-- Reconciliation: issues opened in the daily mart must equal the count in staging.
with mart as (
    select sum(issues_opened) as issues_opened from {{ ref('mart_repo_daily_health') }}
),

staging as (
    select count(*) as issues_opened
    from {{ ref('stg_issues') }}
    where event_type = 'IssuesEvent' and action = 'opened'
)

select
    mart.issues_opened as mart_issues_opened,
    staging.issues_opened as staging_issues_opened
from mart cross join staging
where mart.issues_opened != staging.issues_opened
