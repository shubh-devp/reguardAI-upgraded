# Reguard AI - RBI digital lending corpus notes

This corpus backs the Reguard AI compliance red-teaming project. Scope is fintech
and digital lending (RBI rules only). It was built from two source PDFs given to
me by the project owner. No web search and no regulatory content from model
knowledge was used.

## Source documents

| File | Authority | Instrument | Pages used |
|---|---|---|---|
| `RBI_digital_Guidline2.pdf` | RBI | RBI (Digital Lending) Directions, 2025 (RBI/2025-26/36, DOR.STR.REC.19/21.07.001/2025-26, dated May 8, 2025) | Chapters I-VII (pages 3-20); Annexes I-III not chunked separately (tabular/list content) |
| `RBI_Penal_Charges_2023.pdf` | RBI | Fair Lending Practice - Penal Charges in Loan Accounts (RBI/2023-24/53, DoR.MCS.REC.28/01.01.001/2023-24, dated August 18, 2023) | Circular body (pages 1-3) and one Annex passage on Board-approved interest rate / penal charge policy (page 5) |

Both PDFs are digitally authored. The Digital Lending Directions is clean text.
The Penal Charges circular has a diagonal "Withdrawn" watermark from RBI's site;
that is a rendering artifact and was not transcribed into any passage. All text
was extracted straight from the supplied PDFs. No wording, numbers or legal
content was altered or guessed.

About the "Withdrawn" watermark: RBI stamps circulars that way once a provision
has been superseded or consolidated elsewhere (here, the content of
RBI/2023-24/53 was carried forward into Para 8(ii) and other provisions of the
2025 Digital Lending Directions, which cross-references the circular directly).
This corpus still marks those passages `status: active` because the newer,
controlling instrument incorporates the circular by reference (`RBI-DL-0012`).
If you were relying on this corpus for a real compliance decision you should
confirm on the RBI site whether the original circular has since been separately
superseded.

## How the passages were selected

1. Inventory. Both PDFs were read in full. The Digital Lending Directions runs 24
   printed pages (index + 30 numbered paragraphs across 7 chapters + 3 annexes);
   the Penal Charges circular has a 3-page body plus an Annex tabulating
   amendments to five Master Directions/Circulars.
2. Passage selection. Passages were cut at legally meaningful boundaries, usually
   one numbered paragraph per passage, or a grouped set of sub-clauses that state
   one obligation or a tight group of them. Where a paragraph covers several
   separate obligations (for example Para 9 on disbursal/servicing, or the Chapter
   VI DLG provisions), it was split along its own lettered/numbered sub-structure.
3. Scope. This rebuild replaces the earlier corpus, which was AML/KYC/PMLA
   material and is out of scope now. Coverage here focuses on what matters for
   loophole / fair-lending detection in digital lending: APR / Key Fact Statement
   disclosure, cooling-off period, direct disbursal (no LSP pass-through account),
   penal charges (flat, disclosed, non-compounded, non-discriminatory), RE-LSP due
   diligence and governance, DLA/LSP disclosure, grievance redressal, credit-limit
   consent, data collection/storage/consent, recovery-agent conduct, and First
   Loss / Default Loss Guarantee (FLDG/DLG) structure and caps. Annex I of the
   Digital Lending Directions (a blank CIMS reporting table) and Annex II (worked
   DLG numerical examples) were reviewed but not chunked as separate passages,
   since they are tabular/illustrative rather than freestanding obligations; their
   substance is already in the Para 17 and Para 23 passages. The bulk of the Penal
   Charges Annex (five near-identical amendment tables) is represented by one
   passage (`RBI-PENAL-0010`) instead of five duplicates, since the operative
   language matches Para 3 of the same circular (already in
   `RBI-PENAL-0003` to `RBI-PENAL-0007`) and the extra rows add little for
   retrieval; the one passage kept documents the Board-approved interest-rate
   angle (risk gradation, annualised rate) that Para 3 does not cover.
4. Metadata. `page` is the printed page number in the source PDF. `effective_date`
   is filled in only where the source text itself gives a commencement date for
   that specific provision (for example Para 6 and Para 17 of the Digital Lending
   Directions start on different dates than the rest of the instrument); otherwise
   it is `null`.
5. Text fidelity. Every `text` field is a verbatim transcription of the source
   passage. Where a passage merges lettered sub-points (a), (b), (c) into one
   sentence for chunk coherence it is near-verbatim. No paraphrase, summary or
   interpretation.

## Passage schema

`passage_id` prefixes: `RBI-DL-####` for the 2025 Digital Lending Directions,
`RBI-PENAL-####` for the 2023 Penal Charges circular. IDs are zero-padded and
sequential per source, and stable.

## Data quality

`regulatory_corpus.json` holds 57 passages. It was rebuilt from an earlier
80-passage AML/KYC version, which has been removed.

| Source | Passages | Distinct sections cited |
|---|---|---|
| `RBI_digital_Guidline2.pdf` | 47 | 47 |
| `RBI_Penal_Charges_2023.pdf` | 10 | 10 |
| **Total** | **57** | **57** |

- Passages with page metadata: 57 / 57
- Passages with section metadata: 57 / 57
- Passages with `subsection` = null: 3 / 57 (whole-paragraph passages with no
  further sub-label)
- Passages with `effective_date` = null: 53 / 57 (base text with no
  provision-specific commencement date)
- Duplicate `passage_id` values: 0
- Duplicate `text` values: 0
- All `status` values: `active` (see the Penal Charges watermark note above for
  the one case a reviewer should double-check)

## Benchmark mapping

The 24 clauses in `policy_loophole_eval_benchmark.json` were originally mapped
against 13 placeholder `passage_id` values (`RBI-DL-KFS-APR-01`,
`RBI-DL-COOLOFF-01` and so on) that did not exist in any corpus, because they were
written before this corpus did. All 13 placeholders are now resolved to real
`passage_id`s (for example `RBI-DL-KFS-APR-01` maps to `RBI-DL-0004` +
`RBI-DL-0012`), and every clause's `mapped_passage_ids` was checked to resolve to
a passage that exists in `regulatory_corpus.json`. This mapping is a first pass
based on matching each clause's `topic`/`violation_type` to the closest passage,
so treat it as `review_required` rather than SME-verified before using it as
ground truth for Recall@K / MRR.

## Using this corpus in RAG

It is for the retrieval index only. Embed / BM25-index the `text` field (you can
concatenate `regulation` + `section` + `topic` + `keywords`). It is evidence, not
verdicts, so an auditor or verifier agent should quote or closely paraphrase the
retrieved `text` and cite `passage_id` + `source_document` + `page`. An ungrounded
claim should be flagged, not asserted. The raw PDFs stay the source of truth for
anything informing a real compliance decision.

Note: `RBI_DLG_Digital_Lending_2023.pdf` was removed from `data/regulatory`. It is
an RBI RTI disclosure log, not lending regulation, and it was returning irrelevant
evidence. The corpus, the index and the retrieval results were regenerated after
removing it.
