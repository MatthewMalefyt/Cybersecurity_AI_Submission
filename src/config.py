"""Global settings: paths, seeds, and the feature -> cost-tier assignment."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PHISH_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("PHISH_RESULTS", ROOT / "results"))
FIGS = Path(os.environ.get("PHISH_FIGS", ROOT / "figures"))
for _d in (DATA, RESULTS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

UCI_CSV = DATA / "uci_phishing.csv"
PHIUSIIL_CSV = DATA / "phiusiil.csv"
TARGET = "Result"          # UCI label: -1 = phishing, 1 = legitimate

_SEEDS_ALL = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
SEEDS = _SEEDS_ALL[: int(os.environ.get("PHISH_NSEEDS", len(_SEEDS_ALL)))]

# Acquisition stages ("tiers"), assigned by WHERE the information comes from
# (UCI feature definitions: Mohammad, Thabtah & McCluskey 2014).
TIERS = {
    # 0: computable from the URL string alone
    0: ["having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
        "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain", "port",
        "HTTPS_token"],
    # 1: needs the page fetched and parsed
    1: ["Favicon", "Redirect", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
        "Submitting_to_email", "on_mouseover", "RightClick", "popUpWidnow", "Iframe"],
    # 2: needs an external service (TLS check, WHOIS, DNS, traffic rank, search index)
    2: ["SSLfinal_State", "Domain_registeration_length", "Abnormal_URL", "age_of_domain",
        "DNSRecord", "web_traffic", "Page_Rank", "Google_Index",
        "Links_pointing_to_page", "Statistical_report"],
}
ALL_COLS = TIERS[0] + TIERS[1] + TIERS[2]
assert len(ALL_COLS) == 30 and len(set(ALL_COLS)) == 30
