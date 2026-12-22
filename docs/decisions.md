# Design decisions

## 1. Every value needs a quote, and the quote is checked

An extraction model's worst failure is a plausible value that is not in the document: a due date
worked out from "Net 15", a PO number from another invoice in its context, a total rounded on the
way out. Asking for the value alone gives a program nothing to check. Asking for the value and the
shortest span it was read from does: the quote must appear in the document after normalizing case,
spacing, curly quotes, and dashes, and the value must appear in the quote. A value that fails is
kept in `fields` with the reason, for review, and left out of `record`, so downstream code only
ever sees values the document states.

This proves a value is in the document. It does not prove it is the right value for the field: a
model that quotes the wrong line passes. That is what the labelled evaluation is for.

## 2. Type-aware value checks

Strings must appear inside the quote. Numbers (`int`, `float`, or `Decimal`) must equal a number
written in it, so `1547.2` matches "£1,547.20" but `1547` does not. A number is read in both
grouping conventions, so "1.547,20 €" and "CHF 1'547.20" match too; a separator only counts as
grouping when it splits off three digits, so "1,5" is 1.5 and never 15. Dates need their day as a
number and their month as a number or a name, which accepts "2 November 2026", "20-11-2026", and
"Nov 15" without a date parser, and still rejects a date computed from "Net 15". A four-digit year
in the quote must be the value's year, so a date moved to another year fails, while "Nov 15" has
no year to check. A month name counts only as a whole word (the full name, its three-letter
abbreviation, or "Sept"), so "mar" in "summary" is not March. Booleans and categorical fields
(enums and `Literal`) only need a real quote, because "GBP" is rightly read from "£" and "yes"
can be said many ways.

## 3. Problems go back to the model, once per attempt

A reply that is not JSON or fails pydantic validation is sent back with the errors; so is a valid
reply whose quotes fail. Models fix both reliably when told exactly what is wrong ("invoice_number:
quote is not in the document"). The last attempt is returned as is, so the cost is bounded by
`max_attempts` and a stubborn field ends up ungrounded rather than looping.

Each stated value is validated on its own, with the field's type, constraints and validators, so
every bad value is reported in one round and a field the model returns as null is never a schema
error. A required field the model says the document does not state is not sent back: the prompt
already allows null, and "total: Field required" reads as an order to produce one, which is how
values get invented. It is reported as not stated and the record is withheld. A field that accepts
null (`note: str | None`) is null in the record instead, and one with a default gets its default.
Model validators (`@model_validator`) check how fields relate, so they are not held against a
single value while the record is half filled: they run once, on the grounded record, and a record
they reject is withheld.

## 4. Flat records of scalar fields

Every field is a string, number, boolean, date, enum, or optional of one. Nested objects and lists
need quote rules for every element and a way to match predicted list items to labelled ones before
they can be scored; that is a different tool. Line items are better extracted as their own records.

## 5. One prompt per document, no chunking

The whole document goes in one request. Chunking would need rules for merging partial records and
for fields stated twice, and long-context models make it unnecessary for invoices, contracts, and
forms. A document too long for the model's context fails loudly instead of being silently cut.

## 6. Field-level scores, with wrong values counted twice

`extractly eval` scores each field separately because one bad field hides in an average. A wrong
value counts against precision (a wrong value was reported) and recall (the right one was missed),
the usual convention for slot filling. Ungrounded values count as not predicted, so the score
measures what downstream code would actually receive. `--min-f1` turns it into a CI gate for prompt
and model changes. A `Decimal` value is written to the predictions file as a string, so a number
and a plain decimal string are compared as numbers.

## 7. OpenAI-compatible endpoints, no JSON mode flag

The client sends plain chat completions without `response_format`, which not every compatible
server accepts. Parsing tolerates code fences, and the validation loop covers the rest. No
`temperature` either, since some current models reject anything but the default.
