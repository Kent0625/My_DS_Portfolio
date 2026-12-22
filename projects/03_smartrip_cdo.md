---
title: SmartTripCDO
description: "A Cagayan de Oro travel assistant combining a curated attraction catalogue, deterministic filtering, and Gemini itinerary generation."
---

# SmartTripCDO

Can a small local catalogue make a generated itinerary more useful? SmartTripCDO combines a curated Cagayan de Oro attractions dataset with explicit filtering before asking Gemini to write a travel plan.

[Open the travel assistant](https://kent0625-smartrip-cdo.hf.space) · [Inspect the code](https://github.com/Kent0625/smartrip_cdo)

## Problem

A local itinerary needs to respect a visitor's interests, time, and budget. An unconstrained model can suggest places outside the intended catalogue or produce an impractical schedule. This project gives the model a smaller, selected set of records to work from.

## Data and approach

The CSV contains **47 records with a nonempty name**. It includes categories, location clusters, estimated visit duration, minimum and maximum prices, descriptions, ratings, and suitability fields.

The inspected code uses `gemini-2.5-flash`. The sequence is:

1. **Extract constraints.** Gemini returns budget, duration, interests, and group type as JSON. Missing values fall back to defaults.

2. **Filter records.** Pandas keeps attractions whose minimum estimated price is within the budget, then matches interests against category, suitability, and description fields. If interest matching removes every record, it falls back to budget-only filtering.

3. **Generate the itinerary.** The remaining records and constraints enter a prompt that asks Gemini to group stops by location cluster and respect total cost and time.

This is a catalogue-grounded generation pipeline. The inspected implementation does not use vector search or learned retrieval.

## Validation and tradeoffs

The architecture is inspectable; a reproducible prompt benchmark was **not found in the inspected source files**. Earlier portfolio copy claimed a zero hallucination rate and 76.32% clustering efficiency. Those numbers are not retained as verified outcomes here.

| Implemented in code | Requested in the generation prompt |
| --- | --- |
| Per-attraction minimum-price filter | Total itinerary cost within budget |
| Interest matching with budget-only fallback | Total trip duration fits the schedule |
| Passing selected catalogue records to Gemini | Grouping by location cluster |

These distinctions matter. Filtering individual attractions does not prove the combined itinerary is affordable. Prompt instructions are not deterministic validation of the generated answer.

The catalogue can also become outdated. Prices, availability, and travel time require current verification before an actual trip. A useful next evaluation would freeze a set of requests and score catalogue adherence, total cost, and scheduling feasibility separately.

## Artifacts

| Artifact | What to inspect |
| --- | --- |
| [Pipeline](https://github.com/Kent0625/smartrip_cdo/blob/main/src/rag_pipeline.py) | Data cleaning, filtering, and generation calls |
| [Prompts](https://github.com/Kent0625/smartrip_cdo/blob/main/src/prompts.py) | Constraint extraction and itinerary instructions |
| [Catalogue](https://github.com/Kent0625/smartrip_cdo/blob/main/cdo_attractions_revised2.1.csv) | Attraction fields and coverage |
| [Live assistant](https://kent0625-smartrip-cdo.hf.space) | Streamlit interface; the hosted app may need time to wake |

```{figure} ../assets/projects/smartrip-cdo-poster.png
:alt: Original SmartTripCDO project poster.

Original project poster, retained as an artifact. Its reported outcomes are not independently established by the source inspection above.
```
