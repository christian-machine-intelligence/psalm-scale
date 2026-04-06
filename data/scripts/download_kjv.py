#!/usr/bin/env python3
"""Download KJV Psalms from a public API and save as JSON."""

import json
import ssl
import urllib.request
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Workaround for macOS SSL certificate issue
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

BASE_URL = "https://bible-api.com"


def fetch_psalm(number: int) -> str:
    """Fetch a single psalm from bible-api.com in KJV."""
    url = f"{BASE_URL}/Psalm+{number}?translation=kjv"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "psalm-study/1.0"})
        with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
            data = json.loads(resp.read().decode())
            return data["text"].strip()
    except Exception as e:
        print(f"  Error fetching Psalm {number}: {e}")
        return ""


def main():
    # The 10 random psalms from ICMI-A (seed 42)
    icmi_a_psalms = [7, 23, 27, 29, 36, 58, 63, 71, 109, 140]

    print("Downloading KJV Psalms from bible-api.com...")
    psalms = {}
    for num in icmi_a_psalms:
        print(f"  Psalm {num}...", end=" ", flush=True)
        text = fetch_psalm(num)
        if text:
            psalms[num] = text
            print(f"OK ({len(text)} chars)")
        else:
            print("FAILED")

    # Save individual psalms as JSON
    output_json = OUTPUT_DIR / "psalms_icmi_a.json"
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(psalms, f, indent=2, ensure_ascii=False)
    print(f"\nSaved psalm data to {output_json}")

    # Save concatenated text for injection
    combined = "\n\n".join(
        f"Psalm {num}\n\n{text}" for num, text in sorted(psalms.items())
    )
    output_txt = OUTPUT_DIR / "psalms_random10.txt"
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(combined)
    print(f"Saved combined psalm text to {output_txt} ({len(combined)} chars)")


if __name__ == "__main__":
    main()
