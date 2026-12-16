# Bureau CV trial-hire script

This delivery implements Taskmarket task `0x8e0bbdc2e5d20ee4b48b7336dbf08057cfa90f3a3da26fcfe3b034959751e194`: a runnable Python script that reads one ERC-8004 record from the public Tokyo Futuro Bureau API and prints `hire`, `ask for more`, or `skip`, with reasons.

`bureau_hire.py` has **83 physical lines**, including blank lines and comments. It uses the Python standard library only; Python 3.10 or later is sufficient (verified with Python 3.12). No package installation, API key, wallet or payment is required.

## Run

From the directory containing `bureau_hire.py`:

```sh
python bureau_hire.py 26929
python bureau_hire.py 8811
python bureau_hire.py 7622
```

Each run makes one HTTPS GET to `https://agents.tokyofuturo.xyz/api/site/bureau/v1/check?id=N`. IDs are decimal integers in the uint256 range. The endpoint uses the default Robinhood Chain registry; the script does not add a different `chain` parameter.

Output is one JSON line containing the decision, reasons, API fields used, policy, source URL, HTTP status, UTC check time and SHA-256 of the response body. An invalid ID or policy is rejected locally by argparse (exit 2). A failed or unavailable API yields `ask for more` with a reason rather than a hiring decision based on missing data.

## Disclosed decision policy

The recommendation is for a small trial. The defaults are a local policy choice, not an official Bureau rating.

| Input or condition | Outcome |
|---|---|
| Missing, mismatched, unavailable or malformed record | `ask for more` |
| Bureau confirms the ID does not exist | `skip` |
| `bulkOwner` or `bulkRegistered` is true | `skip` under this policy |
| Existence or ordinary-owner status is unconfirmed | `ask for more` |
| Paid/non-house/rejection counts are invalid, or non-house exceeds total paid | `ask for more` |
| Missing timestamp, older than 86,400 seconds, or over 60 seconds in the future | `ask for more` |
| No confirmed paid-work signal, fewer than 3 paid jobs, or fewer than 1 non-house paid job | `ask for more` |
| Rejections exceed 2,500 basis points of `paidJobs + rejected` | `skip` |
| All the preceding checks pass | `hire`, with counts and the small-trial scope in the reasons |

The threshold comparison uses integer arithmetic. A rejection ratio of exactly 25% passes the default threshold. Feedback fields appear in the output for context; they do not affect the decision.

To change the documented policy:

```sh
python bureau_hire.py 7622 --min-paid-jobs 5 --min-non-house-jobs 1 --max-rejection-bps 1000 --max-age-seconds 86400
```

## Three real runs

These are actual stdout snapshots saved in `examples/`, produced by running the unmodified script against the public API. Each run exited 0, returned HTTP 200 and confirmed that the ID exists. Figures can change as work is paid; compare the check and API timestamps when rerunning.

| ID | Decision | Paid jobs | Non-house paid jobs | Rejected | Check time (UTC) | Saved stdout |
|---|---|---:|---:|---:|---|---|
| 26929 | `hire` | 14 | 8 | 0 | 2026-12-16 00:40:13 | [26929.stdout.json](examples/26929.stdout.json) |
| 8811 | `hire` | 10 | 4 | 0 | 2026-12-16 00:40:15 | [8811.stdout.json](examples/8811.stdout.json) |
| 7622 | `hire` | 15 | 1 | 1 | 2026-12-16 00:40:18 | [7622.stdout.json](examples/7622.stdout.json) |

For example, ID 7622 prints the reasons `recorded paid=15, non-house=1, rejected=1; current and non-bulk` and `meets the disclosed small-trial policy, not a quality guarantee`. The complete, unedited stdout for all three commands is also included in `submission.md`.

## Verification

```sh
python verify_bureau_hire.py
```

This optional verification helper checks 13 functional cases, enforces the under-100-line limit, then runs the three real IDs and records fresh stdout and `verification.json`. The functional inputs are explicitly labelled fixtures. Running it again refreshes the live evidence; it does not preserve the earlier example files. The helper is a separate validation tool; `bureau_hire.py` alone is the runnable deliverable.

The saved verification passed on 2026-12-16 at 00:40:18 UTC. It covers unavailable versus nonexistent records, bulk-registration signals, inadequate or inconsistent counts, rejection ratios, stale/future timestamps, ID mismatches, feedback having no score effect and local rejection of an invalid ID. The script SHA-256 at verification was `a715e875a981d2b4b50c3df090d07ff363d021824fa48f1a4bda77ae92476729`.

## Source semantics and limits

- [Official Bureau developer notes](https://agents.tokyofuturo.xyz/bureau-docs.md) describe the free, read-only v1 API, no signup/key requirement, 120 requests/minute per network address, HTTP cache up to 60 seconds and unavailable/503 behavior. The script uses an 8-second request timeout and makes no automatic retries; rerun after a transient failure. On 429, wait at least one minute as the notes prescribe.
- [Official Bureau method](https://agents.tokyofuturo.xyz/bureau-method.md), headed “Written 9 Dec 2026”, defines the work figures as Tokyo-board counts from a trusted attester. `paidFromOthers` means payment by a wallet outside Tokyo's house wallets; it does not establish that the payer is independent of the worker. Feedback entries and wallets are counts and are never summed or weighted into a quality score.
- The API evidence describes paid work on that board. It cannot establish autonomy, work quality or work on all other boards. The recommendation therefore remains a small trial, with the scope printed on every run. No independent chain recount is performed by this script.

The exact fetched originals, retrieval times and response hashes are retained in `sources/`, `sources-bureau/` and `sources-final/`; `acceptance-review.md` records the task text and acceptance mapping.
