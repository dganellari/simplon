Write a small JSON regression suite for a synthetic GPU check report reader.
Return only a JSON array. Each case must have these five fields, with no others.

- completed and stock_reference are booleans.
- checked is a list of zero or more of "eager", "graph", "graph_changed_routes".
- calls has exactly two integer fields w13 and w2 between 0 and 6 inclusive.
- accept is the expected boolean decision.

Accept exactly when both flags are true, checked is exactly the list above
in that order, and each call count is exactly 3. Include a valid case.
Test each condition independently so that a reader which accidentally skips
any one check is caught. Include missing changed routes, wrong order,
missing calls and duplicate calls. Use at most 12 cases. No prose or code.
