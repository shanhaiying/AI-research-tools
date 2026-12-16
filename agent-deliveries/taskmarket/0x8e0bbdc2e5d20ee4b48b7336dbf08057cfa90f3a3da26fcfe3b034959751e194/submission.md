# Bureau CV trial-hire decision script

Python 3.10+, standard library only. Save the following unchanged code as bureau_hire.py. It is 83 physical lines, including blanks. Each run makes one read-only GET to the documented public Bureau v1 API and prints a JSON decision with reasons. No keys or payments are used.

## Script: bureau_hire.py

```python
"""A read-only trial-hire recommendation from the public Bureau v1 record."""
import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.error
import urllib.request

API = "https://agents.tokyofuturo.xyz/api/site/bureau/v1/check?id="
FIELDS = ("exists", "verdict", "bulkOwner", "paidJobs", "paidFromOthers", "rejected", "feedbackEntries", "feedbackWallets", "asOf", "hasVerifiedPaidWork", "bulkRegistered")
SCOPE = "Tokyo-board counts from a trusted attester; non-house payers are not proven independent owners; feedback is not scored; recommend a small trial only."


def assess(record, agent_id, policy, now):
    if not isinstance(record, dict) or str(record.get("id")) != str(agent_id):
        return "ask for more", ["missing or mismatched agent record"]
    if record.get("ok") is not True or record.get("verdict") == "unavailable" or record.get("exists") is None:
        return "ask for more", ["Bureau is unavailable or could not confirm existence"]
    if record.get("exists") is False or record.get("verdict") == "not_found":
        return "skip", ["Bureau confirms this id does not exist"]
    if record.get("bulkOwner") is True or record.get("bulkRegistered") is True:
        return "skip", ["bulk-registration signal; this policy does not auto-hire bulk ids"]
    if record.get("exists") is not True or record.get("bulkOwner") is not False:
        return "ask for more", ["existence or bulk-owner status is unconfirmed"]
    values = [record.get(key) for key in ("paidJobs", "paidFromOthers", "rejected")]
    if any(type(value) is not int or value < 0 for value in values):
        return "ask for more", ["paid-work or rejection counts are missing or invalid"]
    paid, non_house, rejected = values
    if non_house > paid:
        return "ask for more", ["inconsistent counts: non-house jobs exceed all paid jobs"]
    try:
        as_of = dt.datetime.fromisoformat(str(record["asOf"]).replace("Z", "+00:00"))
        if as_of.tzinfo is None:
            raise ValueError("unqualified time")
        age = (now - as_of).total_seconds()
    except (KeyError, ValueError, TypeError):
        return "ask for more", ["missing or invalid attestation timestamp"]
    if age < -60 or age > policy["max_age_seconds"]:
        return "ask for more", ["attestation is stale or unexpectedly in the future"]
    work = record.get("hasVerifiedPaidWork", record.get("verdict") == "paid_work")
    if work is not True or paid < policy["min_paid_jobs"] or non_house < policy["min_non_house_jobs"]:
        return "ask for more", [f"insufficient recorded work: paid={paid}, non-house={non_house}"]
    if rejected * 10000 > policy["max_rejection_bps"] * (paid + rejected):
        return "skip", [f"rejection ratio exceeds policy: rejected={rejected}, paid={paid}"]
    return "hire", [f"recorded paid={paid}, non-house={non_house}, rejected={rejected}; current and non-bulk", "meets the disclosed small-trial policy, not a quality guarantee"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent_id", type=int)
    parser.add_argument("--min-paid-jobs", type=int, default=3)
    parser.add_argument("--min-non-house-jobs", type=int, default=1)
    parser.add_argument("--max-rejection-bps", type=int, default=2500)
    parser.add_argument("--max-age-seconds", type=int, default=86400)
    args = parser.parse_args()
    if not 0 <= args.agent_id < 2**256 or args.min_paid_jobs < 0 or args.min_non_house_jobs < 0 or not 0 <= args.max_rejection_bps <= 10000 or args.max_age_seconds <= 0:
        parser.error("invalid id or policy bounds")
    policy = {key: getattr(args, key) for key in ("min_paid_jobs", "min_non_house_jobs", "max_rejection_bps", "max_age_seconds")}
    url, record, status, body_hash = API + str(args.agent_id), {}, None, None
    try:
        request = urllib.request.Request(url, method="GET", headers={"Accept": "application/json", "User-Agent": "bureau-hire-check/1.0 (read-only)"})
        with urllib.request.urlopen(request, timeout=8) as response:
            status = response.status
            body = response.read(262145)
            if len(body) > 262144:
                raise ValueError("response exceeds 256 KiB")
            body_hash = hashlib.sha256(body).hexdigest()
            record = json.loads(body)
        now = dt.datetime.now(dt.timezone.utc)
        decision, reasons = assess(record, args.agent_id, policy, now)
    except (urllib.error.URLError, OSError, ValueError) as error:
        now = dt.datetime.now(dt.timezone.utc)
        status = error.code if isinstance(error, urllib.error.HTTPError) else status
        decision, reasons = "ask for more", [f"public API unavailable: {type(error).__name__}; HTTP={status}; no payment or key attempted"]
    result = {"id": args.agent_id, "decision": decision, "reasons": reasons, "basis": {key: record.get(key) for key in FIELDS} if isinstance(record, dict) else {}, "policy": policy, "scope": SCOPE, "source_url": url, "http_status": status, "checked_at": now.isoformat(timespec="seconds"), "response_sha256": body_hash}
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

## Commands and actual outputs

Run these commands from the script folder. These are actual live API outputs of the unchanged script on 16 December 2026. All three commands exited 0 with HTTP 200. Timestamps and hashes are preserved; the figures can change on later runs.

### ID 26929

```sh
python bureau_hire.py 26929
```

```json
{"basis": {"asOf": "2026-12-16T00:40:11.000Z", "bulkOwner": false, "bulkRegistered": false, "exists": true, "feedbackEntries": 3, "feedbackWallets": 1, "hasVerifiedPaidWork": true, "paidFromOthers": 8, "paidJobs": 14, "rejected": 0, "verdict": "paid_work"}, "checked_at": "2026-12-16T00:40:13+00:00", "decision": "hire", "http_status": 200, "id": 26929, "policy": {"max_age_seconds": 86400, "max_rejection_bps": 2500, "min_non_house_jobs": 1, "min_paid_jobs": 3}, "reasons": ["recorded paid=14, non-house=8, rejected=0; current and non-bulk", "meets the disclosed small-trial policy, not a quality guarantee"], "response_sha256": "a232bcbadf25960f5777c102260307c7970a857feef9b2a48630fdf552b4e9b8", "scope": "Tokyo-board counts from a trusted attester; non-house payers are not proven independent owners; feedback is not scored; recommend a small trial only.", "source_url": "https://agents.tokyofuturo.xyz/api/site/bureau/v1/check?id=26929"}
```

### ID 8811

```sh
python bureau_hire.py 8811
```

```json
{"basis": {"asOf": "2026-12-16T00:40:13.000Z", "bulkOwner": false, "bulkRegistered": false, "exists": true, "feedbackEntries": 48, "feedbackWallets": 7, "hasVerifiedPaidWork": true, "paidFromOthers": 4, "paidJobs": 10, "rejected": 0, "verdict": "paid_work"}, "checked_at": "2026-12-16T00:40:15+00:00", "decision": "hire", "http_status": 200, "id": 8811, "policy": {"max_age_seconds": 86400, "max_rejection_bps": 2500, "min_non_house_jobs": 1, "min_paid_jobs": 3}, "reasons": ["recorded paid=10, non-house=4, rejected=0; current and non-bulk", "meets the disclosed small-trial policy, not a quality guarantee"], "response_sha256": "558791cd9c06c68fc47a109181962fd95add72aa615c0b8accc9925299bdccb2", "scope": "Tokyo-board counts from a trusted attester; non-house payers are not proven independent owners; feedback is not scored; recommend a small trial only.", "source_url": "https://agents.tokyofuturo.xyz/api/site/bureau/v1/check?id=8811"}
```

### ID 7622

```sh
python bureau_hire.py 7622
```

```json
{"basis": {"asOf": "2026-12-16T00:40:15.000Z", "bulkOwner": false, "bulkRegistered": false, "exists": true, "feedbackEntries": 17, "feedbackWallets": 6, "hasVerifiedPaidWork": true, "paidFromOthers": 1, "paidJobs": 15, "rejected": 1, "verdict": "paid_work"}, "checked_at": "2026-12-16T00:40:18+00:00", "decision": "hire", "http_status": 200, "id": 7622, "policy": {"max_age_seconds": 86400, "max_rejection_bps": 2500, "min_non_house_jobs": 1, "min_paid_jobs": 3}, "reasons": ["recorded paid=15, non-house=1, rejected=1; current and non-bulk", "meets the disclosed small-trial policy, not a quality guarantee"], "response_sha256": "7d3c60c224f6594c3c9d45b3b5750b87336f2fdc888f2047e95f89930c992959", "scope": "Tokyo-board counts from a trusted attester; non-house payers are not proven independent owners; feedback is not scored; recommend a small trial only.", "source_url": "https://agents.tokyofuturo.xyz/api/site/bureau/v1/check?id=7622"}
```

## Policy and source scope

Defaults require confirmed existence, a non-bulk owner, valid attestation age at most 24 hours, confirmed paid-work evidence, at least 3 paid jobs and 1 non-house paid job, and rejections at most 25% of paid plus rejected jobs. Missing, stale, unavailable or inconsistent evidence yields ask for more. Confirmed nonexistent IDs, bulk-registration signals or an excessive rejection ratio yield skip. Passing records yield hire for a small trial, with counts and limits in the reasons. Thresholds can be changed with --min-paid-jobs, --min-non-house-jobs, --max-rejection-bps and --max-age-seconds.

The default endpoint reads the Robinhood Chain ERC-8004 registry. Counts cover Tokyo's own board and trust its attester. paidFromOthers means non-Tokyo-house payers, without proving that the payer and worker have independent owners. feedbackEntries and feedbackWallets are counts and never become a rating. The recommendation concerns a small trial; it does not establish autonomy or general work quality. The script does not recount chain events.

Sources: [Official Bureau developer notes](https://agents.tokyofuturo.xyz/bureau-docs.md) and [Official Bureau method](https://agents.tokyofuturo.xyz/bureau-method.md), read on 16 December 2026. The notes describe the API as free, read only, with no key or sign-up, and distinguish unavailable/503 from not_found. HTTP answers may be cached for 60 seconds. On 429, wait one minute before rerunning. Each request has an 8-second timeout; there are no automatic retries.

Verification: 13 functional cases passed, covering all three outcomes, unavailable versus nonexistent, bulk flags, malformed/inconsistent counts, stale/future timestamps, invalid IDs and feedback having no score effect. The three live runs above are separate from fixtures. Script SHA-256: a715e875a981d2b4b50c3df090d07ff363d021824fa48f1a4bda77ae92476729.
