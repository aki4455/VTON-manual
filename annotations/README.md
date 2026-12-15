# Annotations (AI-written)

The proposal planned catalog text written by me and 150 queries written by classmates. There was not
enough time, so both were written by AI agents (Claude, Anthropic) looking at the garment photos.
This is the largest change from the proposal and is reported as a limitation.

## catalog.jsonl — 300 garments

One line per garment of the seeded subset (`data/subset/ids.txt`):
`{"id", "sentence", "type", "colour", "pattern", "sleeve", "neckline"}`.
The sentence is one English product-style description (12–30 words); the five tags come from fixed
lists (see `scripts/02_merge_annotations.py`). Six agents wrote 50 garments each
(`parts/catalog_batch1..6.jsonl`); every tag was checked against the lists.

## queries.jsonl — 50 garments × 3 languages = 150 queries

For 50 seeded target garments (`data/subset/splits.json`), one shopper-style query each in
**Uzbek (Latin script)**, **Russian** and **English**, with the same content in the three languages, so that
the language is the only difference. Split by garment: 17 garments (51 queries) for tuning the hybrid's
fusion constant, 33 garments (99 queries) for the final test.

**Independence:** the query writer saw only the photos and was told not to open the catalog files, so
the queries do not copy the catalog's wording on purpose. Both were still written by the same kind of
model, so they share some vocabulary; this favours keyword search in English (see the report).

**To check:** the Uzbek queries should be read by a native speaker. `uzbek_queries_to_check.md` lists all 50
next to their English meaning, with an empty column for marks.
