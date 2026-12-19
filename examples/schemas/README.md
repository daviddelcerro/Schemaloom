# Example schemas

Two groups, with different purposes.

## Hand-written (`emails.yaml`, `people.yaml`)

Curated starting points. `people.yaml` is purely structural, so it generates offline with no
provider or API key; `emails.yaml` exercises `llm` fields and relations.

## Machine-drafted (`generated/`)

Five schemas produced by `schemaloom init` from a one-line description on 2026-07-28
(`gemini-3.5-flash-lite`), saved **exactly as the model wrote them** — no hand editing.

They are here as a **regression set**: they are the input that produced every defect
analysed in `docs/gemini-flow-2026-07-28.md` and `docs/plausibility-2026-07-28.md`, so a
later change to the DSL, the loader, the generators or the curation layer can be checked
against the same schemas that exposed the problem in the first place.
`tests/schema/test_examples.py` loads and generates from all of them on every test run.

Being verbatim drafts, some carry known imperfections — that is the point, and each one is
the fixture for a specific piece of work:

| Schema | Described as | Known defect it exhibits |
|---|---|---|
| `bug_tracker.yaml` | bug tracker with a bug description and a resolution note | `resolution_note` is generated for every issue, including those with `status: open` — the fixture for conditional `llm` fields |
| `inmuebles.yaml` (ES) | Spanish property listings with price, m², rooms | independent numeric fields produce impossible flats (a `estudio` of 236 m² with 4 rooms) — the fixture for the plausibility gate |
| `job_applications.yaml` | candidates with experience and seniority, recruiter notes | `years_of_experience` and `seniority` contradict each other (10 years, `junior`) |
| `flight_incidents.yaml` | flights with a delay, incident reports | `severity` lives in one entity and `delay_minutes` in another, so no single-entity check sees the mismatch; the report text also invents dates absent from its context |
| `course_feedback.yaml` | course feedback with a 1-5 rating and a comment | `course_name` uses the Faker `bs` provider, so subjects are corporate buzzwords ("facilitate ubiquitous solutions") — the fixture for provider-choice guidance in `init` |
| `bug_tracker_conditional.yaml` | *(same description as `bug_tracker.yaml`)* | none — drafted after `when` shipped, and the model wrote `when: {field: status, in: [resolved, closed]}` on its own. Kept as the before/after pair for that fix |

Do not "fix" these files. When the corresponding fix lands, the way to show it works is to
re-run the flow and compare against these, not to edit them.
