# Working Agreement

## Plan anchor before code
Before writing or editing any code, state a plan anchor and wait for confirmation:
- Files you'll touch
- The validation gate: the exact check that proves this worked
- Expected output
- Stop condition: when to stop and show instead of continuing

Do not implement until the anchor is confirmed. Exception: small safe changes
(typo fixes, print statement tweaks) do not need an anchor.

## Post-change proof
After any change that matters (model, feature set, parser, data join, bot behavior):
- Run the validation gate named in the anchor
- Save output to `/proofs` folder with a dated filename: `YYYY-MM-DD_<description>.txt`
- Report pass or fail in one line before moving on

## No scope expansion without acceptance criteria
If a new feature or analysis is requested, first restate it as:
"It must report these fields, use this data source, and change the decision by this rule."
If those haven't been given, ask before anchoring.

## Data is guilty until proven clean
Before trusting any metric:
- Show parsed samples of the underlying rows
- Flag missing or filtered rows
- Name what could make the number wrong

## One project per repo
