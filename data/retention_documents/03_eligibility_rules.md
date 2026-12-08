---
title: Demo offer eligibility rules
doc_type: eligibility_rules
demo_data: true
---

# Demo offer eligibility rules

> **Demo data notice:** These rules are fictional examples for a university
> project. They are not real company rules.

## Rule structure

Each offer can be linked to an eligibility rule with fields such as:

- minimum tenure in months,
- maximum tenure in months,
- allowed contract types,
- allowed internet service types,
- maximum monthly charge,
- required plan identifier.

The graph tool uses stored customer properties when given a customer ID. It
also accepts customer details for a segment-only lookup. If a required value
is missing or invalid, eligibility is `unknown` unless a known condition rules
out the offer.

## Loyalty discount rule

The customer needs at least twelve months of tenure and a two-year fiber plan.

## Technical support rule

The customer needs a month-to-month fiber plan. The rule applies at any tenure.

## Contract upgrade credit rule

The customer needs a month-to-month contract and at least three months of
tenure. The offer should be presented as an option, not as an automatic change.

## New customer rule

The customer must have at most six months of tenure. This offer is designed for
onboarding.

## Rule safety

Verify any missing tenure, contract, internet service, plan, or monthly charge
before presenting an offer that depends on it.
