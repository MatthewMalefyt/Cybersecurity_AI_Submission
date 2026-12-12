"""Optional (Step 7): build a 'measured' cost schedule in microseconds.

Tier 0 : measured by src.cross_dataset (results/tier0_timing.json).
Tier 1 : median latency of fetching a page, measured on BENIGN, well-known domains only.
Tier 2 : median DNS lookup + TLS handshake on the same domains, used as a PROXY for external
         lookups (WHOIS / rank / search-index lookups are NOT measured; say so in the paper, or
         substitute your own measurements).
Do not point this at suspected phishing URLs. Needs internet access.
"""
import json
import socket
import ssl
import statistics as st
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config

DOMAINS = ["example.com", "python.org", "wikipedia.org", "mozilla.org", "github.com",
           "apache.org", "gnu.org", "kernel.org", "w3.org", "iana.org"]


def timed(fn):
    t0 = time.perf_counter()
    try:
        fn()
    except Exception:
        return None
    return (time.perf_counter() - t0) * 1e6


def main(reps=3):
    dns, tls, get = [], [], []
    for d in DOMAINS:
        for _ in range(reps):
            dns.append(timed(lambda: socket.getaddrinfo(d, 443)))
            def handshake():
                with socket.create_connection((d, 443), timeout=5) as s:
                    ssl.create_default_context().wrap_socket(s, server_hostname=d).close()
            tls.append(timed(handshake))
            get.append(timed(lambda: urllib.request.urlopen(f"https://{d}", timeout=8).read(200000)))
    med = lambda v: st.median([x for x in v if x is not None])
    t0_us = json.loads((config.RESULTS / "tier0_timing.json").read_text())["us_per_url"] / 9
    sched = {"fixed": [0, med(get), 0], "per": [t0_us, 50.0, med(dns) + med(tls)]}
    (config.RESULTS / "measured_costs.json").write_text(json.dumps(sched, indent=2))
    print(sched)


if __name__ == "__main__":
    main()
