-- The text corpus for the RAG assistant: one document per issue thread (latest title and body
-- plus the first human comments) and per release note. content_hash lets the vector sync
-- re-embed only documents that changed.
with latest_issue as (
    select *
    from {{ ref('stg_issues') }}
    qualify row_number() over (partition by issue_key order by event_at desc, event_id desc) = 1
),

ranked_comments as (
    select
        issue_key,
        comment_id,
        commenter_login,
        comment_created_at,
        comment_body,
        row_number() over (
            partition by issue_key order by comment_created_at, comment_id
        ) as comment_rank
    from {{ ref('stg_comments') }}
    where not is_pull_request and not commenter_is_bot and trim(comment_body) != ''
),

thread_comments as (
    select
        issue_key,
        string_agg(
            '**@' || commenter_login || '** (' || strftime(comment_created_at, '%Y-%m-%d') || '):'
            || chr(10) || comment_body,
            chr(10) || chr(10)
            order by comment_rank
        ) as comments_text
    from ranked_comments
    where comment_rank <= {{ var('rag_max_comments') }}
    group by issue_key
),

issue_docs as (
    select
        'issue:' || latest_issue.issue_key as doc_id,
        latest_issue.repo_name,
        'issue_thread' as doc_type,
        latest_issue.issue_number,
        coalesce(latest_issue.issue_created_at, latest_issue.event_at) as created_at,
        latest_issue.issue_url as url,
        coalesce(latest_issue.issue_title, '') as title,
        trim(
            coalesce(latest_issue.issue_body, '')
            || coalesce(
                chr(10) || chr(10) || '## Comments' || chr(10) || chr(10)
                || thread_comments.comments_text,
                ''
            )
        ) as content_text
    from latest_issue
    left join thread_comments using (issue_key)
),

release_docs as (
    select
        'release:' || repo_name || '@' || tag_name as doc_id,
        repo_name,
        'release_note' as doc_type,
        cast(null as integer) as issue_number,
        coalesce(published_at, release_created_at) as created_at,
        release_url as url,
        release_name as title,
        trim(release_body) as content_text
    from {{ ref('stg_release_notes') }}
),

documents as (
    select * from issue_docs
    union all
    select * from release_docs
)

select
    doc_id,
    repo_name,
    doc_type,
    issue_number,
    created_at,
    url,
    title,
    content_text,
    md5(coalesce(title, '') || coalesce(content_text, '')) as content_hash
from documents
where title != '' or content_text != ''
