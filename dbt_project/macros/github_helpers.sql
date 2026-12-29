{#- GitHub timestamps are always UTC like 2025-01-06T15:04:05Z. -#}
{% macro gh_ts(expr) -%}
    try_strptime({{ expr }}, '%Y-%m-%dT%H:%M:%SZ')
{%- endmacro %}

{#- Bots: logins ending in [bot] or bot (github-actions[bot], k8s-ci-robot, pytorchmergebot). -#}
{% macro is_bot(login) -%}
    coalesce(regexp_matches(lower({{ login }}), '(\[bot\]|bot)$'), false)
{%- endmacro %}

{#- True when any label in a varchar[] matches the bug pattern from dbt_project.yml. -#}
{% macro has_bug_label(labels) -%}
    coalesce(
        len(list_filter(
            {{ labels }}, lambda lbl: regexp_matches(lower(lbl), '{{ var("bug_label_pattern") }}')
        )) > 0,
        false
    )
{%- endmacro %}

{#- 'a', 'b', 'c' from a list var, for use in an IN (...) list. -#}
{% macro quoted_list(values) -%}
    {%- for v in values %}'{{ v }}'{% if not loop.last %}, {% endif %}{% endfor -%}
{%- endmacro %}
