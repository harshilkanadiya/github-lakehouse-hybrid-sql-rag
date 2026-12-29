-- One row per published release, from the GitHub API (ingestion/fetch_release_docs.py).
-- Columns are cast explicitly because DuckDB infers JSON types from the data it sees.
select
    cast(release_id as bigint) as release_id,
    cast(repo_name as varchar) as repo_name,
    cast(tag_name as varchar) as tag_name,
    coalesce(cast(name as varchar), cast(tag_name as varchar)) as release_name,
    coalesce(cast(body as varchar), '') as release_body,
    cast(url as varchar) as release_url,
    cast(author_login as varchar) as author_login,
    coalesce(cast(is_prerelease as boolean), false) as is_prerelease,
    {{ gh_ts('cast(created_at as varchar)') }} as release_created_at,
    {{ gh_ts('cast(published_at as varchar)') }} as published_at
from {{ source('raw', 'release_notes') }}
