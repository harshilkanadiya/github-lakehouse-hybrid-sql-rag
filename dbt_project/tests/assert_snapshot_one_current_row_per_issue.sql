-- SCD2 integrity: every issue has exactly one current version (dbt_valid_to is null).
select
    issue_key,
    count(*) as current_versions
from {{ ref('snap_issue_states') }}
where dbt_valid_to is null
group by issue_key
having count(*) != 1
