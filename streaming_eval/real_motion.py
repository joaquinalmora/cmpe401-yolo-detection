"""Compare holding vs causal linear projection on known identities in public drone trajectories."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

COMMIT = "aab1d03369acd2516261166cdbeebda621ffb0fd"
BLOBS = {"0933_1":"2a44630700e97cb0aca06a198b751fbcc9ab78b9", "0933_2":"fb7ce6839143277d559bfc9806a85d0f94db09a3",
         "0943_1":"9ae71413e18a3a06d7e6c62a4922fd490ad6c68a", "0943_2":"45d029fd119c1bf2182c234c94643e0c21a5bad9"}
SUPPLEMENT = {
    "0934_1":"8ce908ee1da5d9fbc900c3b9c19b418edf4c7b8b", "0934_2":"4608575e309a7eae5c131d5d732422b3bc553860",
    "0939_1":"6f66bc06ecdb1964888fd3932eb9370fcaba822e", "0939_2":"7abacb3580d30def814e07aeb200e20e23ae4d05",
    "0940_1":"fe1df28cdb1d0fd9a8b115ab0d5a1d90cced6e4b", "0940_2":"3b120240882ff928ef4ea6d86fd9a0704471b624",
    "0944_1":"3f73c2ae10e6ddffd9c5a37e419e8515719225d1", "0944_2":"2d0e4d090172c8785dc70b2764da9f0c519062d5",
}
URL = "https://raw.githubusercontent.com/DerKevinRiehl/trajectory_analysis/" + COMMIT
DELAYS = {"80ms":2, "1000ms":25}
GROUPS = ["all","stopped","turning"]


def load(path):
    positions, measured = [], []
    with path.open() as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if float(row["frame_nr"]) != i or abs(float(row["time"])-i/25) > 1e-7:
                raise ValueError(f"Expected complete 25 Hz track at row {i} in {path}")
            positions.append(complex(float(row["state1"]),float(row["state2"])))
            measured.append(float(row["measurement_available"]) == 1)
    return positions, measured


def collect():
    return {delay:{group:[] for group in GROUPS} for delay in DELAYS}


def score(positions, measured, groups):
    for delay, lag in DELAYS.items():
        for now in range(lag+12,len(positions)):
            seen = now-lag
            if not all(measured[i] for i in (now,seen,seen-12)):
                continue
            center, previous = positions[seen], positions[seen-12]
            projected = center + (center-previous)*lag/12
            pair = (abs(center-positions[now]),abs(projected-positions[now]))
            groups[delay]["all"].append(pair)
            if now >= 12 and measured[now-12]:
                delta = positions[now]-positions[now-12]
                if abs(delta) <= 0.5*12/25:
                    groups[delay]["stopped"].append(pair)
                if now >= 24 and measured[now-24]:
                    first = positions[now-12]-positions[now-24]
                    if min(abs(first),abs(delta)) >= 12/25:
                        angle = abs(math.atan2((first.conjugate()*delta).imag,(first.conjugate()*delta).real))
                        if math.degrees(angle) >= 10:
                            groups[delay]["turning"].append(pair)


def summarize(groups):
    result = {}
    for delay, strata in groups.items():
        result[delay] = {}
        for group, pairs in strata.items():
            metrics = {"ticks":len(pairs)}
            for column, estimator in enumerate(["held","projected"]):
                values = sorted(p[column] for p in pairs)
                metrics[f"{estimator}_median_m"] = round(statistics.median(values),5) if values else None
                metrics[f"{estimator}_p95_m"] = round(values[math.ceil(.95*len(values))-1],5) if values else None
            result[delay][group] = metrics
    return result


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--tracks",type=Path,help="Folder for four pinned authors’ CSV files")
    inputs.add_argument("--single-track",type=Path,help="Score one compatible CSV for reproduction tests")
    parser.add_argument("--fetch",action="store_true",help="Download missing pinned tracks into --tracks")
    parser.add_argument("--supplement",action="store_true",help="Use the separate eight-track coverage supplement")
    args = parser.parse_args()
    if args.fetch and not args.tracks:
        parser.error("--fetch needs --tracks")
    recordings, metadata, frames = {}, {}, {}
    blobs = SUPPLEMENT if args.supplement else BLOBS
    for key in (blobs if args.tracks else ["example"]):
        if args.tracks:
            rec, car = key.split("_")
            path = args.tracks/f"{key}.csv"
            url = f"{URL}/data_trajectories/4_kalman_filtered/DJI_{rec}/VEHICLE_{car}_obb.csv"
            if args.fetch and not path.exists():
                import urllib.request
                path.parent.mkdir(exist_ok=True,parents=True)
                with urllib.request.urlopen(url,timeout=45) as response:
                    data = response.read()
            else:
                data = path.read_bytes()
            sha = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
            if sha != blobs[key]:
                raise ValueError(f"{key} Git blob identity mismatch")
            if not path.exists():
                path.write_bytes(data)
            metadata[key] = {"url":url,"git_blob":sha,"sha256":hashlib.sha256(data).hexdigest()}
        else:
            path, rec = args.single_track, "example"
        pos, support = load(path)
        frames[rec] = frames.get(rec,0) + len(pos)
        score(pos, support, recordings.setdefault(rec,collect()))
    combined = collect()
    for values in recordings.values():
        for delay in DELAYS:
            for group in GROUPS:
                combined[delay][group].extend(values[delay][group])
    print(json.dumps({"design":"delayed trajectory observations, known vehicle identity, no detector inference",
                      "tracks":metadata,"input_frames":frames,
                      "excluded_by_recording":{k:{d:frames[k]-len(v[d]["all"]) for d in DELAYS} for k,v in recordings.items()},
                      "recordings":{k:summarize(v) for k,v in recordings.items()},"pooled":summarize(combined)},indent=2))


if __name__ == "__main__":
    run()
