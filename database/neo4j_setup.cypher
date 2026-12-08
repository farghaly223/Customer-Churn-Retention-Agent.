// Demo graph data for the Customer Churn Retention Agent.
// This is fictional sample data for a university project, not real company data.
// The script is idempotent: MERGE prevents duplicate nodes and relationships.

CREATE CONSTRAINT customer_id_unique IF NOT EXISTS
FOR (c:Customer) REQUIRE c.customer_id IS UNIQUE;

CREATE CONSTRAINT plan_id_unique IF NOT EXISTS
FOR (p:Plan) REQUIRE p.plan_id IS UNIQUE;

MERGE (segHigh:Segment {segment_id: 'SEG-HIGH'})
SET segHigh.name = 'High Value',
    segHigh.description = 'Long-tenure customers with premium plans';

MERGE (segRisk:Segment {segment_id: 'SEG-RISK'})
SET segRisk.name = 'At Risk',
    segRisk.description = 'Customers with signals that need retention attention';

MERGE (segNew:Segment {segment_id: 'SEG-NEW'})
SET segNew.name = 'New Customer',
    segNew.description = 'Customers in their first months of service';

MERGE (plan2y:Plan {plan_id: 'PLAN-FIBER-2Y'})
SET plan2y.name = 'Fiber Two-Year',
    plan2y.contract = 'Two year',
    plan2y.monthly_price = 95.0,
    plan2y.technology = 'Fiber optic';

MERGE (planFiberM:Plan {plan_id: 'PLAN-FIBER-M'})
SET planFiberM.name = 'Fiber Monthly',
    planFiberM.contract = 'Month-to-month',
    planFiberM.monthly_price = 80.0,
    planFiberM.technology = 'Fiber optic';

MERGE (planBasic:Plan {plan_id: 'PLAN-BASIC-M'})
SET planBasic.name = 'Basic Monthly',
    planBasic.contract = 'Month-to-month',
    planBasic.monthly_price = 45.0,
    planBasic.technology = 'DSL';

MERGE (ruleLoyalty:EligibilityRule {rule_id: 'RULE-LOYALTY'})
SET ruleLoyalty.description = 'Long-tenure two-year fiber customers',
    ruleLoyalty.min_tenure_months = 12,
    ruleLoyalty.allowed_contracts = ['Two year'],
    ruleLoyalty.allowed_internet_services = ['Fiber optic'],
    ruleLoyalty.requires_plan_id = 'PLAN-FIBER-2Y';

MERGE (ruleTech:EligibilityRule {rule_id: 'RULE-TECH'})
SET ruleTech.description = 'Customers on a month-to-month fiber plan',
    ruleTech.allowed_contracts = ['Month-to-month'],
    ruleTech.allowed_internet_services = ['Fiber optic'],
    ruleTech.requires_plan_id = 'PLAN-FIBER-M';

MERGE (ruleUpgrade:EligibilityRule {rule_id: 'RULE-UPGRADE'})
SET ruleUpgrade.description = 'Month-to-month customers with enough tenure',
    ruleUpgrade.min_tenure_months = 3,
    ruleUpgrade.allowed_contracts = ['Month-to-month'];

MERGE (ruleWelcome:EligibilityRule {rule_id: 'RULE-WELCOME'})
SET ruleWelcome.description = 'New customers in their first six months',
    ruleWelcome.max_tenure_months = 6;

MERGE (offerLoyalty:Offer {offer_id: 'OFFER-LOYALTY'})
SET offerLoyalty.name = 'Loyalty discount',
    offerLoyalty.description = 'A temporary discount for eligible long-tenure customers.';

MERGE (offerTech:Offer {offer_id: 'OFFER-TECH'})
SET offerTech.name = 'Free technical support',
    offerTech.description = 'A time-limited support package for eligible fiber customers.';

MERGE (offerUpgrade:Offer {offer_id: 'OFFER-UPGRADE'})
SET offerUpgrade.name = 'Contract upgrade credit',
    offerUpgrade.description = 'A one-time credit for eligible month-to-month customers who upgrade.';

MERGE (offerWelcome:Offer {offer_id: 'OFFER-WELCOME'})
SET offerWelcome.name = 'New customer welcome',
    offerWelcome.description = 'An onboarding package for eligible new customers.';


// Legacy fictional customers for the existing demo flows.
// scripts/init_neo4j.py imports IBM customers without demo segment assignments.

MERGE (custA:Customer {customer_id: 'CUST-1001'})
SET custA.name = 'Demo Customer A',
    custA.tenure = 30,
    custA.monthly_charges = 95.0,
    custA.contract = 'Two year',
    custA.internet_service = 'Fiber optic';

MERGE (custB:Customer {customer_id: 'CUST-1002'})
SET custB.name = 'Demo Customer B',
    custB.tenure = 4,
    custB.monthly_charges = 80.0,
    custB.contract = 'Month-to-month',
    custB.internet_service = 'Fiber optic';

MERGE (custC:Customer {customer_id: 'CUST-1003'})
SET custC.name = 'Demo Customer C',
    custC.tenure = 1,
    custC.monthly_charges = 45.0,
    custC.contract = 'Month-to-month',
    custC.internet_service = 'DSL';


// Offer relationships: AVAILABLE_FOR

MATCH (o:Offer {offer_id: 'OFFER-LOYALTY'}),
      (s:Segment {segment_id: 'SEG-HIGH'})
MERGE (o)-[:AVAILABLE_FOR]->(s);

MATCH (o:Offer {offer_id: 'OFFER-TECH'}),
      (s:Segment {segment_id: 'SEG-RISK'})
MERGE (o)-[:AVAILABLE_FOR]->(s);

MATCH (o:Offer {offer_id: 'OFFER-UPGRADE'}),
      (s:Segment {segment_id: 'SEG-RISK'})
MERGE (o)-[:AVAILABLE_FOR]->(s);

MATCH (o:Offer {offer_id: 'OFFER-WELCOME'}),
      (s:Segment {segment_id: 'SEG-NEW'})
MERGE (o)-[:AVAILABLE_FOR]->(s);


// Offer relationships: REQUIRES_PLAN

MATCH (o:Offer {offer_id: 'OFFER-LOYALTY'}),
      (p:Plan {plan_id: 'PLAN-FIBER-2Y'})
MERGE (o)-[:REQUIRES_PLAN]->(p);

MATCH (o:Offer {offer_id: 'OFFER-TECH'}),
      (p:Plan {plan_id: 'PLAN-FIBER-M'})
MERGE (o)-[:REQUIRES_PLAN]->(p);


// Offer relationships: REQUIRES_RULE

MATCH (o:Offer {offer_id: 'OFFER-LOYALTY'}),
      (r:EligibilityRule {rule_id: 'RULE-LOYALTY'})
MERGE (o)-[:REQUIRES_RULE]->(r);

MATCH (o:Offer {offer_id: 'OFFER-TECH'}),
      (r:EligibilityRule {rule_id: 'RULE-TECH'})
MERGE (o)-[:REQUIRES_RULE]->(r);

MATCH (o:Offer {offer_id: 'OFFER-UPGRADE'}),
      (r:EligibilityRule {rule_id: 'RULE-UPGRADE'})
MERGE (o)-[:REQUIRES_RULE]->(r);

MATCH (o:Offer {offer_id: 'OFFER-WELCOME'}),
      (r:EligibilityRule {rule_id: 'RULE-WELCOME'})
MERGE (o)-[:REQUIRES_RULE]->(r);


// Customer relationships: BELONGS_TO

MATCH (c:Customer {customer_id: 'CUST-1001'}),
      (s:Segment {segment_id: 'SEG-HIGH'})
MERGE (c)-[:BELONGS_TO]->(s);

MATCH (c:Customer {customer_id: 'CUST-1002'}),
      (s:Segment {segment_id: 'SEG-RISK'})
MERGE (c)-[:BELONGS_TO]->(s);

MATCH (c:Customer {customer_id: 'CUST-1003'}),
      (s:Segment {segment_id: 'SEG-NEW'})
MERGE (c)-[:BELONGS_TO]->(s);


// Customer relationships: SUBSCRIBES_TO

MATCH (c:Customer {customer_id: 'CUST-1001'}),
      (p:Plan {plan_id: 'PLAN-FIBER-2Y'})
MERGE (c)-[:SUBSCRIBES_TO]->(p);

MATCH (c:Customer {customer_id: 'CUST-1002'}),
      (p:Plan {plan_id: 'PLAN-FIBER-M'})
MERGE (c)-[:SUBSCRIBES_TO]->(p);

MATCH (c:Customer {customer_id: 'CUST-1003'}),
      (p:Plan {plan_id: 'PLAN-BASIC-M'})
MERGE (c)-[:SUBSCRIBES_TO]->(p);
