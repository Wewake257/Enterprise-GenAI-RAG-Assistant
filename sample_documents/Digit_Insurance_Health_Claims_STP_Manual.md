# Digit Insurance — Health Claims Straight-Through Processing (STP) Manual
**Operations Document:** DIGIT-OPS-STP-2026-v4 | **Target Automation:** 60% STP Claims Adjudication

---

## 1. Straight-Through Processing (STP) Architecture & Objectives
This operating manual governs the automated adjudication and payment release engine for cashless and reimbursement health insurance claims. By orchestrating OCR digital document intake, fraud rule scoring, and API-driven hospital empanelment verification, the engine cuts average claim turnaround time from 4.8 days to under 4 hours for eligible STP files.

## 2. STP Eligibility Criteria
A claim is routed to the Autonomous STP Engine only if all four primary criteria are met:
1. **Network Provider Empanelment:** The treating medical facility must be an active, verified Tier-1 or Tier-2 provider within the Rohini network registry with zero active fraud investigations.
2. **Claim Value Threshold:** Total claimed amount must be less than or equal to ₹75,000 for outpatient procedures and ₹1,50,000 for standardized day-care surgeries (e.g., cataract, appendectomy, dialyses).
3. **Continuous Policy Tenure:** Active policy coverage exceeding 24 continuous months with no break in tenure, eliminating initial waiting period exclusions (Sections 4.1 & 4.2).
4. **Digit OCR Document Integrity:** Medical discharge summary, pharmacy bills, and diagnostic lab reports pass digital OCR validation with minimum character confidence score of 88%.

## 3. Automated Fraud Scoring & Red Flags (Triage Routing)
Incoming claims are dynamically assigned a Fraud Propensity Score (FPS, 0 to 100) via XGBoost:
- **FPS 0 to 25 (Low Risk):** Immediate STP approval and NEFT payment dispatch within 15 minutes.
- **FPS 26 to 65 (Medium Risk):** Route to Junior Claims Adjudicator with highlighted delta variances (e.g., billing discrepancy against tariff schedule).
- **FPS > 65 (High Risk / Fraud Alert):** Automatic freeze, referral to Forensic Investigation Unit (FIU), physical hospital audit triggered within 24 hours.

## 4. Key STP Disqualification Rules (Hard Stops)
- Billing codes not aligned with IRDAI standard tariff package schedule.
- Admission date preceding policy inception date or during 30-day initial waiting window for non-accidental hospitalizations.
- Incongruent diagnosis-to-billing ratio (e.g., ICU charges exceeding 25% of room rent entitlement).
- Unregistered doctor registration number or handwritten prescription without valid medical council registration stamp.

## 5. Escalation Matrix & SLA Governance
- STP Automated Decision: 12 minutes median processing time.
- Level-1 Human Adjudicator Review: Within 4 hours of queue assignment.
- FIU Field Investigation: Maximum 72-hour turnaround with geo-tagged photographic evidence.

