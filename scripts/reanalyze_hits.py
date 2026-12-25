"""Recompute contact events for an existing report without running video models."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from badminton_analysis.analysis.contact import analyze_with_contact_model


def reanalyze(directory):
    directory = Path(directory)
    metadata_path = directory / "metadata.json"
    rally_path = directory / "rallies.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    result = analyze_with_contact_model(directory / "detections.jsonl", court_corners=metadata.get("court", {}).get("corners"))
    if result["hit_detection"]["status"] != "ready":
        raise RuntimeError(result["hit_detection"].get("message", "模型没有就绪"))
    summary = dict(metadata.get("rally_analysis", {}))
    summary.update({key: result[key] for key in ("method", "hit_detection", "candidate_count", "rally_count", "stroke_count")})
    summary["status"] = "experimental"
    summary["rallies"] = [{key: rally[key] for key in ("id", "start_sec", "end_sec", "duration_sec", "stroke_count")} for rally in result["rallies"]]
    metadata["rally_analysis"] = summary
    for path, payload in ((rally_path, result), (metadata_path, metadata)):
        backup = path.with_name(path.stem + ".before-contact.json")
        if path.exists() and not backup.exists():
            backup.write_bytes(path.read_bytes())
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    return result["hit_detection"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_directory", type=Path)
    print(json.dumps(reanalyze(parser.parse_args().report_directory), ensure_ascii=False))
