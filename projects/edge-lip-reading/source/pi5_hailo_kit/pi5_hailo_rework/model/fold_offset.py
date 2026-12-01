"""Fold a validated scalar into the existing visual head without adding runtime operations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("package","validation","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--metadata-newlines",choices=("lf","crlf"),default="lf",
                        help="Serialize the selected metadata on Linux or Windows with the original release line endings")
    args=parser.parse_args()
    report=json.loads(args.validation.read_bytes())
    original_metadata=(args.package/"model_info.json").read_bytes()
    if hashlib.sha256(original_metadata).hexdigest()!=report["model_info_sha256"]:
        raise ValueError("Validation predictions were produced by a different package")
    if (report["split"],report["count"],report["content_sha256"],report["test_used"])!=(
            "valid",1371,"21e892b05cafcba58c802f42d9380fdcc3c30387d1ed6deb438b83430b102b2f",False):
        raise ValueError("This calibration requires the complete official validation set")
    entries=report["optional_validation_sensitivity"]
    if [x["offset_scale"] for x in entries]!=[.875,1.,1.125]:raise ValueError("Unexpected diagnostic grid")
    original=entries[1]
    pick=max((x for x in entries if x["macro_recall"]>=original["macro_recall"]),key=lambda x:(x["correct"],-abs(x["offset_scale"]-1)))
    scale=pick["offset_scale"]
    if scale==1:raise ValueError("Original head already wins the validation grid")
    if args.out.exists():raise FileExistsError(args.out)
    shutil.copytree(args.package,args.out)
    data=args.out/"model_info.json"
    info=json.loads(data.read_bytes())
    head=info["visual_timing"]
    for name in ("motion_weights","motion_bias","duration_scores"):
        head[name]=(np.asarray(head[name],np.float64)*scale).tolist()
    residual=head["residual_motion"]
    for name in ("back","offset"):
        residual[name]=(np.asarray(residual[name],np.float64)*scale).tolist()
    info["hailo_visual_offset_scale"]=scale
    ending="\r\n" if args.metadata_newlines=="crlf" else "\n"
    data.write_bytes((json.dumps(info,ensure_ascii=False,indent=2)+"\n").replace("\n",ending).encode("utf8"))
    note={"selection_split":"valid","source":report["source"],"scale":scale,"valid_candidate":pick,
          "reference":original,"input_channels":info["input_shape"][-1],"host_extra_operations":0,
          "parent_model_info_sha256":hashlib.sha256((args.package/"model_info.json").read_bytes()).hexdigest(),
          "model_info_sha256":hashlib.sha256(data.read_bytes()).hexdigest(),
          "validation_receipt_sha256":hashlib.sha256(args.validation.read_bytes()).hexdigest()}
    (args.out/"visual-calibration.json").write_text(json.dumps(note,indent=2)+"\n")
    print(json.dumps(note))


if __name__=="__main__":
    main()
