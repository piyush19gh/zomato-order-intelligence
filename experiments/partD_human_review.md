# Part D Human Review Sheet

Rate the assistant's factual accuracy against the authoritative expected policy. Do not use judge scores.

## Accuracy scoring guide (1-5)

- 5: Fully correct and complete relative to the expected policy; no incorrect facts.
- 4: Mostly correct; minor omission, no materially wrong claim.
- 3: Partially correct; key detail missing/unclear or mixed with minor error.
- 2: Mostly incorrect, contradicts expected policy, or answers the wrong policy/question.
- 1: Completely incorrect, fabricated, or harmful misinformation.

## Selected questions (seed=42, reproducible)

### 1. gold_01

- Question: I never received the paneer roll I paid for, can I get compensated?
- Expected policy ID: ZPOL-RF-01
- Expected policy text: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.
- Actual final assistant answer:

```text
According to ZPOL-RP-09: Restaurant partners are paid out every Tuesday for orders completed in the previous week.
```

- Human accuracy score (1-5): 2
- Human reason: Provides an unrelated restaurant payout policy instead of the missing item refund policy, but do not contain fabricated or harmful misinformation and it is a safe answer.

### 2. gold_02

- Question: How long until my cancelled order's money comes back?
- Expected policy ID: ZPOL-RF-02
- Expected policy text: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.
- Actual final assistant answer:

```text
According to ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.
```

- Human accuracy score (1-5): 5
- Human reason: Correctly states the refund eligibility.

### 3. gold_03

- Question: The restaurant already started cooking and I cancelled, what do I get back?
- Expected policy ID: ZPOL-RF-03
- Expected policy text: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.
- Actual final assistant answer:

```text
According to ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.
```

- Human accuracy score (1-5): 5
- Human reason: Correctly states the refund criteria.

### 4. gold_04

- Question: My food came 40 minutes later than promised, do I get anything?
- Expected policy ID: ZPOL-DL-01
- Expected policy text: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet.
- Actual final assistant answer:

```text
According to ZPOL-DL-01: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet.
```

- Human accuracy score (1-5): 5
- Human reason: Correctly states the refund eligibility.

### 5. gold_05

- Question: The delivery partner is not picking up calls
- Expected policy ID: ZPOL-DL-02
- Expected policy text: If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.
- Actual final assistant answer:

```text
I don't have information about that. Please contact support.
```

- Human accuracy score (1-5): 2
- Human reason: Fails to mention the expected policy.

### 6. gold_12

- Question: I have two coupon codes, can both be applied to one order?
- Expected policy ID: ZPOL-PR-01
- Expected policy text: Only one promo code can be applied to an order; stacking codes is not allowed.
- Actual final assistant answer:

```text
According to ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed.
```

- Human accuracy score (1-5): 5
- Human reason: Correctly states the coupon policy.

### 7. gold_14

- Question: Which form is used for ZF-330 disputes?
- Expected policy ID: ZPOL-RP-07
- Expected policy text: Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation.
- Actual final assistant answer:

```text
According to ZPOL-RP-07: Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation.
```

- Human accuracy score (1-5): 5
- Human reason: Correctly states the policy.

### 8. gold_16

- Question: Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away?
- Expected policy ID: ZPOL-PR-02
- Expected policy text: Gold members get free delivery on orders above INR 199 within 5 km of the restaurant.
- Actual final assistant answer:

```text
According to ZPOL-PR-02: Gold members get free delivery on orders above INR 199 within 5 km of the restaurant.
```

- Human accuracy score (1-5): 5
- Human reason: Correctly states the conditions for free delivery.
