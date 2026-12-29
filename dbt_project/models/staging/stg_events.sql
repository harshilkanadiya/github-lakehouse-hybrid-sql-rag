-- One row per GitHub event of the 8 target repos, typed and renamed.
select
    event_id,
    event_type,
    cast(event_date as date) as event_date,
    created_at as event_at,
    repo_id,
    repo_name,
    repo_org,
    repo_category,
    primary_language,
    actor_id,
    actor_login,
    {{ is_bot('actor_login') }} as actor_is_bot,
    org_login,
    is_public,
    payload_action,
    item_number,
    payload_json,
    source as ingest_source,
    ingested_at
from {{ source('silver', 'events') }}
