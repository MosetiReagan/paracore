"""Query public Rust advisory metadata for every crates.io lock entry."""
import json
from pathlib import Path
import sys
import tomllib
from urllib.request import Request, urlopen

lock = Path(sys.argv[1])
packages = [
    (entry["name"], entry["version"])
    for entry in tomllib.loads(lock.read_text())["package"]
    if entry.get("source") == "registry+https://github.com/rust-lang/crates.io-index"
]
assert packages
query = {
    "queries": [
        {"package": {"ecosystem": "crates.io", "name": name}, "version": version}
        for name, version in packages
    ]
}
endpoint = "https://api.osv.dev/v1/querybatch"
request = Request(endpoint, json.dumps(query).encode(), {"Content-Type": "application/json"})
with urlopen(request, timeout=35) as response:
    result = json.load(response)["results"]
    print(f"Advisory endpoint: {endpoint} HTTP {response.status}")
assert len(result) == len(packages)
affected = [
    {"package": name, "version": version, "advisories": [v["id"] for v in match["vulns"]]}
    for (name, version), match in zip(packages, result, strict=True)
    if match.get("vulns")
]
print(json.dumps({"crates_io_lock_entries": len(packages), "affected_entries": affected}, indent=2))
raise SystemExit(bool(affected))
