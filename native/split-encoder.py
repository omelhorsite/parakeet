"""Generate six FP16-linked Core ML programs from the pinned encoder."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import tempfile


def keys(line):
    return re.findall(r"\]> (\w+)", line.split(" = ")[0])


def block(lines, layers, first):
    # The first block includes the subsampler. For later blocks walk backwards
    # from both outputs, preserving shared masks, constants and length logic.
    if not first:
        end = next(i for i, line in enumerate(lines) if layers[3] in keys(line))
        program = lines[: end + 1] + lines[-6:]
    else:
        needed = {"encoder", "encoder_length", "mel_to_fp16_dtype_0"}
        body = []
        for line in reversed(lines[4:-2]):
            names = keys(line)
            if needed.isdisjoint(names):
                continue
            if layers[first - 1] in names:
                line = (
                    f"            tensor<fp16, [1, 188, 1024]> {layers[first - 1]} "
                    '= transpose(perm = x_1_perm_0, x = mel)[name = tensor<string, []>("resume")];'
                )
            if " obj_1_cast_fp16 = transpose" in line:
                line = line.replace("audio_signal_cast_fp16)", layers[first + 3] + ")")
            needed.update(re.findall(r" = (\w+)[,)]", line.split("[name =")[0]))
            body.append(line)
        signature = lines[3].replace("fp32, [1, 128, 1501]", "fp16, [1, 1024, 188]")
        program = lines[:3] + [signature] + list(reversed(body)) + lines[-2:]
    if first < 20:
        program = [
            line.replace(" obj_1_cast_fp16 = transpose", " encoder = transpose")
            for line in program
            if " encoder = cast" not in line
        ]
    return ("\n".join(program) + "\n").replace("x = audio_signal_cast_fp16)", f"x = {layers[first + 3]})")


def batch_four(program):
    # Only activations and reshape targets carry a batch dimension.
    # Shared weights, position constants and distance masks stay broadcast.
    shapes = set(re.findall(r"reshape\(shape = (\w+)", program))
    output = []
    for line in program.splitlines():
        if " = const(" in line:
            if line.split(" = ")[0].split()[-1] in shapes:
                line = line.replace(">([1,", ">([4,")
        elif "constexpr_" not in line and " outside_m" not in line.split(" = ")[0]:
            line = re.sub(r"(tensor<\w+, \[)1(?=[,\]])", r"\g<1>4", line)
        if " context_mode = floor_div" in line:
            output.append(line)
            output.append('            tensor<int32, [3]> axes_ctx = const()[name = tensor<string, []>("axes_ctx"), val = tensor<int32, [3]>([1, 2, 3])];')
            line = '            tensor<int32, [4, 1, 1, 1]> mode4 = expand_dims(axes = axes_ctx, x = context_mode)[name = tensor<string, []>("mode4")];'
        if " active_m" in line and " = equal(" in line:
            line = line.replace("x = context_mode", "x = mode4").replace("bool, [4]", "bool, [4, 1, 1, 1]")
        output.append(line)
    return "\n".join(output) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--batch-four", action="store_true", help="Gerar blocos para lotes de quatro")
    args = parser.parse_args()
    source = args.models.absolute() / "Encoder_v2.mlmodelc"
    sums = Path(__file__).with_name("MODELS.sha256").read_text().splitlines()
    for entry in ("coremldata.bin", "model.mil", "weights/weight.bin"):
        with (source / entry).open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if f"{digest.hexdigest()}  models/Encoder_v2.mlmodelc/{entry}" not in sums:
            parser.error(f"Incompatible encoder in {entry}")
    if args.destination.exists():
        parser.error("Escolha uma pasta de destino nova.")
    lines = (source / "model.mil").read_text().splitlines()
    layers = [keys(line)[0] for line in lines if " = layer_norm(" in line and "_norm_out_bias" in line]
    if len(layers) != 24:
        parser.error("Esperadas 24 camadas.")
    with tempfile.TemporaryDirectory(dir=args.destination.parent) as temp:
        root = Path(temp) / "blocks"
        for first in range(0, 24, 4):
            dest = root / f"{first}.mlmodelc"
            dest.mkdir(parents=True)
            # Keep sibling models and blocks relocatable as one engine directory.
            weights = os.path.relpath(source / "weights", args.destination.absolute() / dest.name)
            (dest / "weights").symlink_to(weights)
            # Offsets are specific to the SHA-256 checked protobuf above.
            header = bytearray((source / "coremldata.bin").read_bytes())
            if first:
                header[0x60:0x65] = header[0x93:0x98]  # [1, 1024, 188]
                header[0x66] = 0x90  # FLOAT16 input
            if first < 20:
                header[0x99] = 0x90  # FLOAT16 output
            program = block(lines, layers, first)
            if args.batch_four:
                for offset in (0x60, 0x7D, 0x93, 0xB4):
                    if header[offset] != 1:
                        parser.error("Incompatible batch dimension")
                    header[offset] = 4
                program = batch_four(program)
            (dest / "coremldata.bin").write_bytes(header)
            (dest / "model.mil").write_text(program)
        root.rename(args.destination)


if __name__ == "__main__":
    main()
