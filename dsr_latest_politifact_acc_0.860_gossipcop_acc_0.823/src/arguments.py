import os
from pathlib import Path

DATASETS = ("fakeddit", "politifact", "gossipcop")


def add_data_arguments(parser):
    parser.add_argument("--dataset", "--dataset-name", "--dataset_name", dest="dataset_name",
                        choices=DATASETS, default=os.environ.get("DSR_DATASET", "fakeddit"))
    parser.add_argument("--data-root", "--data_root")
    parser.add_argument("--manifest")
    parser.add_argument("--run-dir")
    parser.add_argument("--bki-root")
    parser.add_argument("--pretrained-root")
    parser.add_argument("--image-root", help="Base directory for relative image paths")
    parser.add_argument("--check-data", action="store_true")
    return parser


def configure_runtime(args, pilot=False):
    dataset = args.dataset_name
    inherit = dataset == os.environ.get("DSR_DATASET", "fakeddit")
    names = {
        "data_root": "DSR_DATA_ROOT", "manifest": "DSR_MANIFEST",
        "run_dir": "DSR_RUN", "bki_root": "DSR_BKI_ROOT",
        "pretrained_root": "DSR_PRETRAINED_ROOT", "image_root": "DSR_IMAGE_ROOT",
    }
    for attr, name in names.items():
        value = getattr(args, attr, None)
        if value is None and (inherit or attr == "pretrained_root"):
            value = os.environ.get(name)
            if attr == "run_dir" and value is None:
                value = os.environ.get("DSR_V2_RUN")
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = str(Path(value).expanduser().resolve())
    os.environ["DSR_DATASET"] = dataset
    os.environ.pop("DSR_V2_RUN", None)
    if pilot and "DSR_RUN" not in os.environ:
        repo = Path(__file__).resolve().parents[1]
        default = "dsr_v2_20261023" if dataset == "fakeddit" and "DSR_DATA_ROOT" not in os.environ else dataset
        os.environ["DSR_RUN"] = str(repo / "artifacts/runtime" / default / "pilot10")
    import config
    if dataset != "fakeddit" and (config.RUN.is_relative_to(config.DEFAULT_RUN) or config.BKI_ROOT == config.DEFAULT_RUN / "bki"):
        raise ValueError("Use a separate run and background cache for each dataset")


def check_data(args):
    if not args.check_data:
        return False
    import json
    from data_catalog import data_summary
    print(json.dumps(data_summary(), ensure_ascii=False, indent=2), flush=True)
    return True
