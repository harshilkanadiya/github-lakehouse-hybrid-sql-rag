-- Pull request speed per repo and week: median (p50) and p90 hours to merge and to first review.
-- Time to first review only counts PRs opened inside the data window whose first human review
-- (not a bot, not the author) is also inside it.
with merged as (
    select
        repo_name,
        pr_key,
        merged_at,
        date_diff('second', pr_created_at, merged_at) / 3600.0 as hours_to_merge
    from {{ ref('stg_prs') }}
    where action = 'closed' and is_merged and merged_at >= pr_created_at
    qualify row_number() over (partition by pr_key order by event_at desc) = 1
),

opened as (
    select
        repo_name,
        pr_key,
        pr_created_at,
        author_login
    from {{ ref('stg_prs') }}
    where action = 'opened'
    qualify row_number() over (partition by pr_key order by event_at) = 1
),

first_review as (
    select
        opened.repo_name,
        opened.pr_key,
        opened.pr_created_at,
        min(reviews.submitted_at) as first_review_at
    from opened
    inner join {{ ref('stg_pr_reviews') }} as reviews
        on
            opened.pr_key = reviews.pr_key
            and opened.author_login != reviews.reviewer_login
            and opened.pr_created_at <= reviews.submitted_at
            and not reviews.reviewer_is_bot
    group by all
),

merge_stats as (
    select
        repo_name,
        cast(date_trunc('week', merged_at) as date) as week_start,
        count(*) as prs_merged,
        quantile_cont(hours_to_merge, 0.5) as p50_hours_to_merge,
        quantile_cont(hours_to_merge, 0.9) as p90_hours_to_merge
    from merged
    group by all
),

review_stats as (
    select
        repo_name,
        cast(date_trunc('week', pr_created_at) as date) as week_start,
        count(*) as prs_reviewed,
        quantile_cont(date_diff('second', pr_created_at, first_review_at) / 3600.0, 0.5)
            as p50_hours_to_first_review,
        quantile_cont(date_diff('second', pr_created_at, first_review_at) / 3600.0, 0.9)
            as p90_hours_to_first_review
    from first_review
    group by all
)

select
    repo_name || '|' || week_start as velocity_key,
    repo_name,
    week_start,
    coalesce(merge_stats.prs_merged, 0) as prs_merged,
    round(merge_stats.p50_hours_to_merge, 2) as p50_hours_to_merge,
    round(merge_stats.p90_hours_to_merge, 2) as p90_hours_to_merge,
    coalesce(review_stats.prs_reviewed, 0) as prs_reviewed,
    round(review_stats.p50_hours_to_first_review, 2) as p50_hours_to_first_review,
    round(review_stats.p90_hours_to_first_review, 2) as p90_hours_to_first_review
from merge_stats
full outer join review_stats using (repo_name, week_start)
