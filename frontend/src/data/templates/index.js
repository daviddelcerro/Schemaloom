// Starter templates offered by the schema editor's template picker.
//
// Same "no backend needed" approach as data/defaultSchema.js: each template is a bundled
// string, not something fetched from the API. The DSL catalog (GET /schema/dsl) describes the
// grammar; these describe *starting points*, which is static content and stays in the bundle.
//
// Every schema here has been checked with `sdg validate` — keep it that way when editing one.

import { DEFAULT_SCHEMA, DEFAULT_SCHEMA_NAME } from "../defaultSchema.js";

export const ECOMMERCE_ORDERS_SCHEMA = `name: ecommerce_orders
seed: 42
entities:
  customers:
    count: 20
    fields:
      customer_id:
        generation_type: faker
        provider: uuid4
      full_name:
        generation_type: faker
        provider: name
      email:
        generation_type: faker
        provider: email
      country:
        generation_type: faker
        provider: country
      signup_date:
        generation_type: rule
        rule: datetime_distribution
        start: 2024-01-01T00:00:00
        end: 2025-06-30T23:59:59
        weekday_bias: [1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.6]

  products:
    count: 15
    fields:
      product_id:
        generation_type: faker
        provider: uuid4
      name:
        generation_type: faker
        provider: catch_phrase
      category:
        generation_type: rule
        rule: categorical
        choices: [electronics, home, clothing, sports, books]
        weights: [0.3, 0.25, 0.2, 0.15, 0.1]
      price:
        generation_type: rule
        rule: uniform
        low: 5.0
        high: 499.99

  orders:
    count: 40
    relations:
      customer:
        entity: customers
      product:
        entity: products
    fields:
      order_id:
        generation_type: faker
        provider: uuid4
      quantity:
        generation_type: rule
        rule: uniform
        low: 1
        high: 5
        dtype: int
      status:
        generation_type: rule
        rule: categorical
        choices: [pending, shipped, delivered, cancelled]
        weights: [0.15, 0.25, 0.55, 0.05]
      order_date:
        generation_type: rule
        rule: datetime_distribution
        start: 2025-01-01T00:00:00
        end: 2025-12-31T23:59:59
        weekday_bias: [0.8, 0.8, 0.8, 0.8, 1.0, 1.4, 1.2]
        hours_peak: [10, 11, 12, 19, 20, 21]
      review:
        generation_type: llm
        single_line: false
        prompt: >
          Write a short, realistic customer review (2-3 sentences) for the product
          "{product.name}" (category: {product.category}), for an order of
          {quantity} unit(s). Vary tone and focus between reviews — some should
          be enthusiastic, some lukewarm, some focused on shipping or price.
        context:
          - relation: product
            field: name
            consistency_anchor: true
          - product.category
          - quantity
`;

export const IOT_SENSORS_SCHEMA = `name: iot_sensors
seed: 7
entities:
  devices:
    count: 10
    fields:
      device_id:
        generation_type: faker
        provider: uuid4
      device_type:
        generation_type: rule
        rule: categorical
        choices: [temperature, humidity, pressure, motion]
        weights: [0.4, 0.3, 0.2, 0.1]
      location:
        generation_type: faker
        provider: city

  readings:
    count: 500
    relations:
      device:
        entity: devices
    fields:
      reading_id:
        generation_type: faker
        provider: uuid4
      value:
        generation_type: rule
        rule: normal
        mean: 22.5
        std: 3.0
      battery_level:
        generation_type: rule
        rule: uniform
        low: 0
        high: 100
        dtype: int
      recorded_at:
        generation_type: rule
        rule: datetime_distribution
        start: 2025-06-01T00:00:00
        end: 2025-06-07T23:59:59
        hours_peak: [8, 9, 10, 17, 18, 19]
`;

export const SOCIAL_REVIEWS_SCHEMA = `name: social_reviews
seed: 13
entities:
  users:
    count: 15
    fields:
      user_id:
        generation_type: faker
        provider: uuid4
      username:
        generation_type: faker
        provider: user_name
      joined_at:
        generation_type: rule
        rule: datetime_distribution
        start: 2023-01-01T00:00:00
        end: 2025-01-01T00:00:00

  posts:
    count: 20
    relations:
      author:
        entity: users
    fields:
      post_id:
        generation_type: faker
        provider: uuid4
      topic:
        generation_type: rule
        rule: categorical
        choices: [technology, travel, food, fitness, music]
        weights: [0.2, 0.2, 0.2, 0.2, 0.2]
      content:
        generation_type: llm
        single_line: false
        prompt: >
          Write a short, casual social media post (2-4 sentences) from the
          perspective of @{author.username} about {topic}. Include a personal
          opinion or experience. Vary sentence structure, vocabulary, and tone
          (excited, skeptical, matter-of-fact) across different posts.
        context:
          - relation: author
            field: username
            consistency_anchor: true
          - topic
      posted_at:
        generation_type: rule
        rule: datetime_distribution
        start: 2025-01-01T00:00:00
        end: 2025-12-31T23:59:59

  comments:
    count: 60
    relations:
      post:
        entity: posts
      commenter:
        entity: users
    fields:
      comment_id:
        generation_type: faker
        provider: uuid4
      text:
        generation_type: llm
        single_line: false
        prompt: >
          Write a short comment (1-2 sentences) from @{commenter.username}
          responding to a post about {post.topic}. Vary the stance across
          comments — agreement, disagreement, a follow-up question, or a
          personal anecdote — so comments don't converge on the same reaction.
        context:
          - post.topic
          - relation: commenter
            field: username
            consistency_anchor: true
      commented_at:
        generation_type: rule
        rule: datetime_distribution
        start: 2025-01-01T00:00:00
        end: 2025-12-31T23:59:59
`;

export const FINANCIAL_TRANSACTIONS_SCHEMA = `name: financial_transactions
seed: 99
entities:
  accounts:
    count: 20
    fields:
      account_id:
        generation_type: faker
        provider: uuid4
      holder_name:
        generation_type: faker
        provider: name
      account_type:
        generation_type: rule
        rule: categorical
        choices: [checking, savings, credit]
        weights: [0.5, 0.3, 0.2]
      opened_at:
        generation_type: rule
        rule: datetime_distribution
        start: 2020-01-01T00:00:00
        end: 2025-01-01T00:00:00

  transactions:
    count: 100
    relations:
      account:
        entity: accounts
    fields:
      transaction_id:
        generation_type: faker
        provider: uuid4
      amount:
        generation_type: rule
        rule: normal
        mean: 120.0
        std: 80.0
      transaction_type:
        generation_type: rule
        rule: categorical
        choices: [purchase, transfer, withdrawal, deposit]
        weights: [0.5, 0.2, 0.2, 0.1]
      is_flagged:
        generation_type: rule
        rule: categorical
        choices: [true, false]
        weights: [0.05, 0.95]
      occurred_at:
        generation_type: rule
        rule: datetime_distribution
        start: 2025-01-01T00:00:00
        end: 2025-12-31T23:59:59
        weekday_bias: [1.0, 1.0, 1.0, 1.0, 1.2, 0.6, 0.4]
      memo:
        generation_type: llm
        single_line: true
        prompt: >
          Write a short, single-line memo (max 8 words) describing a
          {transaction_type} transaction. No greeting, no explanation — just
          the memo text as it would appear on a bank statement.
        context:
          - transaction_type
`;

export const TECH_SUPPORT_SCHEMA = `name: tech_support
seed: 21
entities:
  agents:
    count: 5
    fields:
      agent_id:
        generation_type: faker
        provider: uuid4
      full_name:
        generation_type: faker
        provider: name
      team:
        generation_type: rule
        rule: categorical
        choices: [billing, technical, account]
        weights: [0.34, 0.33, 0.33]

  customers:
    count: 20
    fields:
      customer_id:
        generation_type: faker
        provider: uuid4
      full_name:
        generation_type: faker
        provider: name
      email:
        generation_type: faker
        provider: email

  tickets:
    count: 50
    relations:
      agent:
        entity: agents
      customer:
        entity: customers
    fields:
      ticket_id:
        generation_type: faker
        provider: uuid4
      priority:
        generation_type: rule
        rule: categorical
        choices: [low, medium, high, urgent]
        weights: [0.4, 0.35, 0.2, 0.05]
      category:
        generation_type: rule
        rule: categorical
        choices: [billing, bug, feature_request, account_access]
        weights: [0.3, 0.3, 0.2, 0.2]
      subject:
        generation_type: llm
        single_line: true
        prompt: >
          Write a short, single-line support ticket subject line for a
          {category} issue with {priority} priority. No greeting, no
          signature — just the subject line, as a customer would type it.
        context:
          - category
          - priority
      description:
        generation_type: llm
        single_line: false
        prompt: >
          Write a 2-3 sentence support ticket description as if written by
          the customer {customer.full_name}, describing a {category} issue.
          First person, casual tone, no greeting or signature.
        context:
          - relation: customer
            field: full_name
            consistency_anchor: true
          - category
      created_at:
        generation_type: rule
        rule: datetime_distribution
        start: 2025-01-01T00:00:00
        end: 2025-12-31T23:59:59
`;

/**
 * The template library, in picker order. The first entry is the schema loaded on first render;
 * it stays `emails.yaml` so the picker only adds options without changing first-run behavior.
 *
 * @type {ReadonlyArray<{id: string, label: string, description: string, content: string}>}
 */
export const TEMPLATES = [
  {
    id: "emails",
    label: DEFAULT_SCHEMA_NAME,
    description: "two people per row via a != sender constraint, subject and body from an LLM",
    content: DEFAULT_SCHEMA,
  },
  {
    id: "iot_sensors",
    label: "iot_sensors.yaml",
    description: "purely structural, no LLM fields — 500 readings from normal/uniform rules",
    content: IOT_SENSORS_SCHEMA,
  },
  {
    id: "ecommerce_orders",
    label: "ecommerce_orders.yaml",
    description: "two relations per row, with a review anchored to the ordered product",
    content: ECOMMERCE_ORDERS_SCHEMA,
  },
  {
    id: "tech_support",
    label: "tech_support.yaml",
    description: "a single-line and a multi-line LLM field on the same entity",
    content: TECH_SUPPORT_SCHEMA,
  },
  {
    id: "social_reviews",
    label: "social_reviews.yaml",
    description: "a three-entity chain, with LLM text generated at two of its levels",
    content: SOCIAL_REVIEWS_SCHEMA,
  },
  {
    id: "financial_transactions",
    label: "financial_transactions.yaml",
    description: "a boolean categorical flag next to a single-line LLM memo",
    content: FINANCIAL_TRANSACTIONS_SCHEMA,
  },
];
