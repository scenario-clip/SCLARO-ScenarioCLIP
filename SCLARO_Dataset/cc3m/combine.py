"""
combine.py (CC3M)

Merges per-image Stage-1 (Gemma VLM), Stage-2 (GroundingDINO), and
Stage-3 (SAM focused regions) outputs into a single consolidated
metadata.json + classes.json for the CC3M portion of the SCLARO Dataset.

Usage:
    python combine.py \
        --results_dir /path/to/cc3m_results \
        --image_root_dir /path/to/cc3m/images \
        --output_dir /path/to/output
"""

import os
import json
import argparse
import numpy as np
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_dir", type=str, required=True,
        help="Directory containing gemma_jsons/, dino_results/, sam_results/ subfolders",
    )
    parser.add_argument(
        "--image_root_dir", type=str, required=True,
        help="Root directory of the original CC3M image chunk folders",
    )
    parser.add_argument(
        "--output_dir", type=str, default=".",
        help="Directory to write metadata.json and classes.json",
    )
    args = parser.parse_args()

    path = args.results_dir
    root_dir = args.image_root_dir
    classes_path = os.path.join(args.output_dir, "classes.json")
    metadata_path = os.path.join(args.output_dir, "metadata.json")

    chunks = [str(i) for i in range(332)]
    chunks = [chunk.zfill(5) for chunk in chunks]

    metadata = {"data": []}
    total_actions = set()
    total_objects = set()
    total_relations = set()

    for chunk in chunks:
        chunk_path = os.path.join(path, "sam_results", chunk)
        if not os.path.exists(chunk_path) or not os.path.isdir(chunk_path):
            continue

        for f in tqdm(os.listdir(chunk_path)):
            if not os.path.isdir(os.path.join(chunk_path, f)):
                continue

            sample = {}
            basename = f
            gemma_path = os.path.join(path, "gemma_jsons", chunk, basename + "_gemma.json")
            dino_path = os.path.join(path, "dino_results", chunk, basename + "_grounding_dino.json")
            sam_path = os.path.join(path, "sam_results", chunk, basename + "_grounding_sam.npz")

            try:
                with open(gemma_path, "r") as gf:
                    gemma_data = json.load(gf)
            except (json.JSONDecodeError, FileNotFoundError) as e:
                print(f"Skipping {gemma_path}: {e}")
                continue

            try:
                with open(dino_path, "r") as df:
                    dino_data = json.load(df)
            except (json.JSONDecodeError, FileNotFoundError) as e:
                print(f"Skipping {dino_path}: {e}")
                continue

            try:
                npz_data = np.load(sam_path)
            except FileNotFoundError as e:
                print(f"Skipping {sam_path}: {e}")
                continue

            img_path = os.path.join(root_dir, chunk, basename + ".jpg")
            sample["id"] = basename
            sample["image_path"] = img_path
            sample["action"] = gemma_data["response"]["action"]
            total_actions.add(sample["action"])
            sample["dense_caption"] = gemma_data["response"]["dense caption"]
            sample["relations"] = []

            if "focused_regions" not in gemma_data.keys():
                continue

            sample_objects = set()
            for x in gemma_data["focused_regions"].keys():
                pth = x
                rel = gemma_data["focused_regions"][x]["relation"]
                sample["relations"].append([pth, rel])
                total_relations.add(" ".join(rel))
                if len(rel) > 0:
                    total_objects.add(rel[0])
                    sample_objects.add(rel[0])
                if len(rel) > 2:
                    total_objects.add(rel[2])
                    sample_objects.add(rel[2])

            objects = []
            for obj in list(sample_objects):
                for idx, lbl in enumerate(dino_data["labels"]):
                    if lbl == obj:
                        objects.append([obj, dino_data["boxes"][idx]])
                        break
            sample["objects"] = objects

            metadata["data"].append(sample)

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    with open(classes_path, "w") as f:
        json.dump(
            {
                "objects": list(total_objects),
                "actions": list(total_actions),
                "relations": list(total_relations),
            },
            f,
            indent=4,
        )


if __name__ == "__main__":
    main()