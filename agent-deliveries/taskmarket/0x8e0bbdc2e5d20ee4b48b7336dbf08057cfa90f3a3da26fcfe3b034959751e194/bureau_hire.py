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
