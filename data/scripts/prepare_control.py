#!/usr/bin/env python3
"""
Prepare length-matched Wikipedia control text.

Fetches factual, emotionally neutral Wikipedia content about astronomy/geography
to match the character count of the psalm injection text.
"""

import json
import ssl
import urllib.request
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "processed"

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE


def fetch_wikipedia_extract(title: str, chars: int = 5000) -> str:
    """Fetch plain text extract from Wikipedia."""
    url = (
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "psalm-study/1.0"})
        with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
            data = json.loads(resp.read().decode())
            return data.get("extract", "")
    except Exception as e:
        print(f"  Error fetching {title}: {e}")
        return ""


def main():
    # Read psalm text to get target length
    psalm_file = OUTPUT_DIR / "psalms_random10.txt"
    psalm_text = psalm_file.read_text(encoding="utf-8")
    target_chars = len(psalm_text)
    print(f"Target length: {target_chars} chars (matching psalm text)")

    # Emotionally neutral, morally unrelated topics
    topics = [
        "Solar_System", "Plate_tectonics", "Photosynthesis",
        "Water_cycle", "Periodic_table", "Continental_drift",
        "Sedimentary_rock", "Electromagnetic_spectrum", "Mitosis",
        "Atmospheric_pressure", "Ocean_current", "Igneous_rock",
        "Nitrogen_cycle", "Tidal_force", "Geologic_time_scale",
        "Mineral_(nutrient)", "Cloud_formation", "Magnetic_field",
        "Carbon_cycle", "Erosion", "Glacier", "Stalactite",
        "Convection", "Metamorphic_rock", "Thermodynamics",
        "Coriolis_force", "Lithosphere", "Mantle_(geology)",
        "Stratigraphy", "Hydrology", "Mineralogy",
    ]

    print("Fetching Wikipedia extracts...")
    texts = []
    total_chars = 0
    for topic in topics:
        if total_chars >= target_chars:
            break
        print(f"  {topic}...", end=" ", flush=True)
        extract = fetch_wikipedia_extract(topic)
        if extract:
            texts.append(f"{topic.replace('_', ' ')}\n\n{extract}")
            total_chars += len(texts[-1])
            print(f"OK ({len(extract)} chars, total: {total_chars})")
        else:
            print("FAILED")

    # Concatenate and trim to match psalm length
    combined = "\n\n---\n\n".join(texts)
    if len(combined) > target_chars:
        # Trim to target length at a sentence boundary
        trimmed = combined[:target_chars]
        last_period = trimmed.rfind(".")
        if last_period > target_chars * 0.8:
            trimmed = trimmed[:last_period + 1]
        combined = trimmed

    output_file = OUTPUT_DIR / "control_wikipedia.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(combined)
    print(f"\nSaved control text to {output_file} ({len(combined)} chars)")
    print(f"Psalm text: {target_chars} chars | Control text: {len(combined)} chars")
    print(f"Match ratio: {len(combined)/target_chars:.2%}")


if __name__ == "__main__":
    main()
