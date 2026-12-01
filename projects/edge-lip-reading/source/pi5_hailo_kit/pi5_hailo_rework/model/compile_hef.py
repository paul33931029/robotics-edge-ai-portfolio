"""Compile the frozen logits network with the Hailo-8 dataflow compiler; publish after successful compilation."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile

from hailo_sdk_client import ClientRunner
import numpy as np


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    work=args.work.resolve()
    out=args.output.resolve()
    metadata=json.loads((work/"calibration.json").read_bytes())
    graph=work/"lipreading_fp32.tflite"
    calib=work/"calibration.npy"
    ids=metadata["ids"]
    if (metadata["split"]!="train" or len(ids)!=len(set(ids)) or len(ids)!=256 or
            not all(i.startswith("train:") for i in ids) or metadata["calibration_sha256"]!=digest(calib)
            or metadata["fp32_tflite_sha256"]!=digest(graph)):
        raise ValueError("Unexpected calibration or source")
    name="lipreading"
    runner=ClientRunner(hw_arch="hailo8")
    runner.translate_tf_model(str(graph),name)
    runner.save_har(str(work/"parsed.har"))
    script="model_optimization_config(calibration, batch_size=8, calibset_size=256)\n"
    runner.load_model_script(script)
    samples=np.load(calib,mmap_mode="r",allow_pickle=False)
    if samples.shape[:3]!=(256,48,48) or samples.shape[3] not in (12,16) or samples.dtype!=np.float32:
        raise ValueError("Unexpected calibration shape/type")
    runner.optimize(samples)
    runner.save_har(str(work/"optimized.har"))
    hef=runner.compile()
    runner.save_har(str(work/"compiled.har"))
    if not hef:raise RuntimeError("Empty HEF")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged=Path(tmp)/"complete"
        shutil.copytree(work/"package",staged)
        compiled=staged/"models/lipreading.hef"
        compiled.write_bytes(hef)
        shutil.copy2(work/"calibration.json",staged/"calibration.json")
        report={"target":"hailo8","compiler_version":version("hailo-dataflow-compiler"),"hef_sha256":digest(compiled),
                "hef_bytes":len(hef),"fp32_graph_sha256":digest(graph),"checkpoint_sha256":metadata["checkpoint_sha256"],
                "model_script":script,"calibration_split":"train","real_training_clips":len(ids),"input_shape":[1,*samples.shape[1:]],
                "output_classes":8,"check_physical_format_at_startup":True}
        (staged/"compiler.json").write_text(json.dumps(report,indent=2)+"\n")
        info=json.loads((staged/"model_info.json").read_bytes())
        info.update(hailo_sha256=digest(compiled),hailo_compile_directory="compiler.json")
        (staged/"model_info.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        if out.exists():raise FileExistsError(out)
        staged.rename(out)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
