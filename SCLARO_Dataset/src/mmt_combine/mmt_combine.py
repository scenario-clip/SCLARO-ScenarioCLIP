"""
combine.py (MMT)

Merges per-image Stage-1 (Gemma VLM), Stage-2 (GroundingDINO), and
Stage-3 (SAM focused regions) outputs into a single consolidated
metadata.json + classes.json for the Multi-Moments in Time portion of
the SCLARO Dataset.

Usage:
    python combine.py --root_path /path/to/Multi_Moments_in_Time/videos \
        --storage_path .
"""

import os
import json
import argparse
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root_path",
        type=str,
        required=True,
        help="Path to the Multi-Moments in Time videos directory.",
    )
    parser.add_argument(
        "--storage_path",
        type=str,
        default="./",
        help="Directory containing gemma_jsons/, dino_results/, sam_results/ "
             "subfolders, and where metadata.json/classes.json will be written.",
    )
    args = parser.parse_args()

    storage_path = args.storage_path
    root_path = args.root_path

    chunks = os.listdir(root_path)
    total_actions = chunks
    classes_path = os.path.join(storage_path, "classes.json")
    metadata_path = os.path.join(storage_path, "metadata.json")
    metadata = {"data": []}
    total_objects = set()
    total_relations = set()

    for chunk in tqdm(chunks):
        chunk_path = os.path.join(storage_path, "sam_results", chunk)
        if not os.path.isdir(chunk_path):
            continue
        for sub_chunk in os.listdir(chunk_path):
            sub_chunk_path = os.path.join(chunk_path, sub_chunk)
            if not os.path.isdir(os.path.join(sub_chunk_path)):
                continue
            for f in os.listdir(sub_chunk_path):
                if not os.path.isdir(os.path.join(sub_chunk_path, f)):
                    continue
                sample = {}
                basename = f"{chunk}/{sub_chunk}/{f}"
                gemma_path = os.path.join(
                    storage_path, "gemma_jsons", chunk, sub_chunk, f + "_gemma.json"
                )
                dino_path = os.path.join(
                    storage_path, "dino_results", chunk, sub_chunk,
                    f + "_grounding_dino.json",
                )
                with open(gemma_path, "r") as gf:
                    gemma_data = json.load(gf)
                with open(dino_path, "r") as df:
                    dino_data = json.load(df)

                sample["id"] = basename
                sample["image_path"] = gemma_data["image"]
                sample["action"] = chunk
                sample["relations"] = []
                sample["dense_caption"] = gemma_data["response"]["dense caption"]

                og_foc = gemma_data["focused_regions"]
                sample_objects = set()
                for x in og_foc.keys():
                    pth = x
                    rel = og_foc[x]["relation"]
                    sample["relations"].append([pth, rel])
                    total_relations.add(" ".join(rel))
                    labels = og_foc[x]["labels"]
                    total_objects.update(labels)
                    sample_objects.update(labels)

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
                "relations": list(total_relations),
                "actions": total_actions,
            },
            f,
            indent=4,
        )


if __name__ == "__main__":
    main()