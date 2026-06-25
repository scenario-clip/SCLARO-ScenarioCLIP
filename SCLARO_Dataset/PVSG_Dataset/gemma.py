"""
gemma.py (PVSG)

Driver script that invokes VidOrDataset (and, optionally, EpicKitchenDataset)
to generate the gemma_jsons/ output for PVSG's VidOR sub-source directly
from PVSG's own ground-truth relation annotations.
"""

import argparse
from dataloaders.vidor_dataset import VidOrDataset
from dataloaders.epic_kitchen_dataset import EpicKitchenDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True,
                        help="Root directory of the VidOR data (containing pvsg.json's referenced frames)")
    parser.add_argument("--pvsg_json", type=str, required=True,
                        help="Path to PVSG's pvsg.json annotation file")
    parser.add_argument("--storage_dir", type=str, required=True,
                        help="Output directory for generated gemma_jsons/")
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    # dataset = EpicKitchenDataset(root_dir=args.root_dir, storage_dir=args.storage_dir,
    #                               pvsg_json=args.pvsg_json, num_workers=args.num_workers,
    #                               need_frames=True, need_jsons=False)
    dataset = VidOrDataset(
        root_dir=args.root_dir,
        storage_dir=args.storage_dir,
        pvsg_json=args.pvsg_json,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()