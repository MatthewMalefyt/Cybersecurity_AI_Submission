"""Tier-0 feature extractor: UCI-style ternary features computed from a raw URL.

Approximates the rules of Mohammad et al. (-1 = phishing-like, 0 = suspicious, 1 = legitimate-like).
Because the original UCI file has no raw URLs these rules cannot be validated row-by-row;
state this in your limitations section.
"""
import re
import time
from urllib.parse import urlsplit
from src import config

TIER0 = config.TIERS[0]
_IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_HEXIP = re.compile(r"^0x[0-9a-f]+$", re.I)
SHORTENERS = {"bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly", "adf.ly",
              "bit.do", "tr.im", "cli.gs", "tiny.cc", "lnkd.in", "db.tt", "qr.ae", "cur.lv",
              "rb.gy", "cutt.ly", "shorturl.at", "v.gd"}


def extract(url):
    u = url if "://" in url else "http://" + url
    try:
        p = urlsplit(u)
        host = (p.hostname or "").lower()
        try:
            port = p.port
        except ValueError:
            port = -1
    except ValueError:
        return [0] * len(TIER0)

    is_ip = bool(_IPV4.match(host) or _HEXIP.match(host) or host.startswith("["))
    n = len(url)
    h = host[4:] if host.startswith("www.") else host
    dots = h.count(".")
    return [
        -1 if is_ip else 1,                                   # having_IP_Address
        1 if n < 54 else (0 if n <= 75 else -1),              # URL_Length
        -1 if host in SHORTENERS else 1,                      # Shortining_Service
        -1 if "@" in url else 1,                              # having_At_Symbol
        -1 if url.rfind("//") > 7 else 1,                     # double_slash_redirecting
        -1 if "-" in host else 1,                             # Prefix_Suffix
        1 if dots <= 1 else (0 if dots == 2 else -1),         # having_Sub_Domain
        -1 if port not in (None, 80, 443) else 1,             # port
        -1 if "https" in host else 1,                         # HTTPS_token
    ]


def extract_batch(urls):
    return [extract(u) for u in urls]


def time_extraction_us(urls, repeats=3):
    """Median microseconds per URL for the whole Tier-0 feature vector."""
    import numpy as np
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        extract_batch(urls)
        runs.append((time.perf_counter() - t0) / len(urls) * 1e6)
    return float(np.median(runs))
