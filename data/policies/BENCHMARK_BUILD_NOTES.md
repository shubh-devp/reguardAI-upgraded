# Reguard AI - notes on how the data package was put together

## Which PDFs were used and why

Four PDFs were uploaded. Only two are actually on-topic RBI text and those are the
only two used for `corpus/regulatory_corpus.json`:

- `RBI_digital_Guidline2.pdf` - RBI (Digital Lending) Directions, 2025
- `RBI_Penal_Charges_2023.pdf` - Fair Lending Practice - Penal Charges circular

The third file, `RBI_DLG_Digital_Lending_2023.pdf`, turned out to be an RBI RTI
disclosure log (forex / UPI / HR / currency FAQs). It has no digital-lending
obligations in it, so nothing was taken from it. DLG (Default Loss Guarantee)
rules are already in the Digital Lending Directions themselves, in Chapter VI,
Paras 18-28, so nothing is missing. Nothing was invented to fill the gap.

## What was generated

- `corpus/regulatory_corpus.json` - 57 passages, from the two PDFs above only.
  No AML/KYC/PMLA, GDPR/DPDP or HIPAA content.
- `policies/*.md` - 6 fictional lender digital-lending policies (QuickLend,
  RapidCredit, PixelPay, TrustLend, SwiftCash, CredEasy), each with 2 clause-pairs
  (4 clauses) across 12 topics.
- `benchmarks/policy_loophole_eval_benchmark.json` - 24 cases (12 loophole / 12
  compliant), train 16 / dev 5 / test 3, each mapped to real `passage_id`s.

## Checks that were run

1. Every benchmark `source_doc` has a matching policy file.
2. Every `clause_text` appears word for word in its policy file.
3. Every `mapped_passage_ids` entry points at a real corpus `passage_id`.
4. Every loophole case has a non-empty `violation_type` and `evidence_summary`
   tied to the passage(s) it cites.
5. Every compliant case has a non-null `evidence_summary` and
   `violation_type: null`.
6. All 24 cases checked, label balance 12/12, splits exactly 16/5/3.
7. No AML/KYC/GDPR/DPDP/HIPAA content (checked for regulation-level references,
   not just stray words).
8. Both JSON files parse and re-serialize cleanly.
9. No RBI evidence was made up; every citation traces to a passage already
   extracted from the source PDFs.

One thing to know: `RBI_DLG_Digital_Lending_2023.pdf` was removed from
`data/regulatory`. It was returning irrelevant regulatory evidence, so the corpus,
the index and the retrieval results were all regenerated after removing it.
