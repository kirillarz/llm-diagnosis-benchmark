# Manual name review for the train full run

The review in `review.csv` covers 659 distinct `(reference, hypothesis)` pairs from
the original `review_pending.csv`. Decisions concern equivalence of disease names,
not whether a diagnosis is clinically justified by a complaint.

Decision rule: `match` only when the names identify the same condition. A subtype,
complication, symptom, possible cause, or different diagnosis is `no_match`.
Duplicate pairs were decided once after case and whitespace normalization. The 12
`match` pairs are:

- allergy → allergic reaction
- bronchial asthma → asthma
- chicken pox → chickenpox; varicella; varicella (chickenpox)
- dengue → dengue fever
- diabetes → diabetes mellitus
- drug reaction → adverse drug reaction; drug-induced adverse reaction; medication side effect; medication side effects
- typhoid → typhoid fever

The other 647 pairs in `review.csv` are `no_match`. This conservative rule also
marks related but nonidentical names such as common cold → viral rhinitis and
pneumonia → community-acquired pneumonia as `no_match`.

Terminology checks: WHO, https://www.who.int/europe/news-room/questions-and-answers/item/public-health-advice-on-dengue-fever/ ; CDC, https://www.cdc.gov/chickenpox/hcp/clinical-overview/index.html ; WHO, https://www.who.int/news-room/fact-sheets/detail/typhoid .

The judge log contains 900 `api_error` rows. These had no valid verdict; the
decisions in `review.csv` were made from names independently of those failures.
