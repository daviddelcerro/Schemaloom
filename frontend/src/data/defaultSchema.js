// Default schema shown in the editor on first load.
//
// TEMPORARY SIMPLIFICATION: this is a verbatim copy of examples/schemas/emails.yaml,
// inlined as a bundled string because there is no static-file/examples serving yet.
// Once the backend exposes example schemas (or they are served statically), this constant
// should be replaced by a fetch of the real example so the two never drift.

export const DEFAULT_SCHEMA_NAME = "emails.yaml";

export const DEFAULT_SCHEMA = `name: emails_between_people
seed: 42

entities:
  person:
    count: 15
    fields:
      person_id:
        generation_type: faker
        provider: uuid4
      full_name:
        generation_type: faker
        provider: name
      email:
        generation_type: rule
        rule: derived
        from: [full_name]
      age:
        generation_type: rule
        rule: normal
        mean: 42
        std: 12
        dtype: int
      department:
        generation_type: rule
        rule: categorical
        choices: [engineering, sales, support, marketing]
        weights: [0.4, 0.25, 0.2, 0.15]

  email_message:
    count: 100
    relations:
      sender:
        entity: person
      recipient:
        entity: person
        constraint: "!= sender"
    fields:
      message_id:
        generation_type: faker
        provider: uuid4
      sent_at:
        generation_type: rule
        rule: datetime_distribution
        start: 2024-01-01T00:00:00
        end: 2024-12-31T23:59:59
        weekday_bias: [0.2, 0.2, 0.2, 0.2, 0.15, 0.025, 0.025]
        hours_peak: [9, 10, 11, 14, 15, 16]
      subject:
        generation_type: llm
        prompt: >-
          Write a concise email subject line for a message from {sender.full_name}
          to {recipient.full_name} in the context of the {sender.department} team.
          Output ONLY the subject line itself: plain text, no markdown, no bold,
          no quotation marks, no "Subject:" prefix, no bracketed placeholders like
          [Project Name], single line.
        context:
          - sender.full_name
          - recipient.full_name
          - sender.department
      body:
        generation_type: llm
        prompt: >-
          Write the body of an email with the subject "{subject}" from
          {sender.full_name} to {recipient.full_name}, sent on {sent_at}.
          Keep it professional. Any relative dates or deadlines you mention (e.g.
          "next week", "by Friday", "last month") must be plausible relative to
          the sent date above. Invent concrete, specific, plausible details (names,
          dates, numbers, project names) — never use bracketed placeholders like
          [Project Name], [Date], [Name], [Your Job Title], or [insert date].
          Output ONLY the email body itself: no markdown formatting and no bold
          asterisks (**), do not restate the subject line or write "Subject:"/
          "**Subject:**" anywhere, and do not add any closing notes, explanations,
          or "Note:" commentary about the email after the signature — end at the
          sign-off.
        context:
          - subject
          - sent_at
          - relation: sender
            field: full_name
            consistency_anchor: true
          - relation: recipient
            field: full_name
            consistency_anchor: true
`;
