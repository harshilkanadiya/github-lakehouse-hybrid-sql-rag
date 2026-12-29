-- A pull request can never be merged before it was opened. Returns offending rows (0 = pass).
select
    pr_key,
    pr_created_at,
    merged_at
from {{ ref('stg_prs') }}
where merged_at < pr_created_at
