"""Export the original packed MLP tables and tied BF16 embedding for the AX620E runner."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoint import Checkpoint


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    outer = json.loads((source / "config.json").read_text())
    config = outer.get("text_config", outer)
    layers = config["layer_types"]
    width, inner, vocab = (config[key] for key in ("hidden_size", "intermediate_size", "vocab_size"))
    model = Checkpoint(source)
    embedding = model.get("model.embed_tokens.weight")
    if embedding.shape != (vocab, width) or embedding.dtype.name != "bfloat16":
        raise ValueError("Unexpected tied embedding format")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)

    with TemporaryDirectory(prefix=".packed-weights-", dir=output.parent) as directory:
        stage = Path(directory)
        with (stage / "embedding.bf16").open("wb") as file:
            embedding.tofile(file)
        with (stage / "mlp.bin").open("wb") as data, (stage / "mlp.tsv").open("w") as index:
            for layer in range(len(layers)):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    name = f"model.layers.{layer}.mlp.{projection}"
                    packed, scale, zero = model.components(name)
                    outputs, inputs = (width, inner) if projection == "down_proj" else (inner, width)
                    if (packed.shape != (outputs, inputs // 2) or scale.shape != (outputs, inputs // 16)
                            or scale.shape != zero.shape):
                        raise ValueError(f"Unexpected G16 layout in {name}")
                    for part, value in (("packed", packed), ("scale", scale), ("zero", zero)):
                        data.write(bytes((-data.tell()) % 128))
                        index.write(f"{layer}.{projection}.{part}\t{data.tell()}\t{value.nbytes}\n")
                        value.tofile(data)
        architecture = f"{width} {inner} {vocab} 256 {len(layers)}\n" + "\n".join(layers) + "\n"
        (stage / "architecture.txt").write_text(architecture)
        stage.rename(output)
    print(f"{output}: {(output / 'mlp.bin').stat().st_size} packed MLP bytes, {embedding.nbytes} embedding bytes")


if __name__ == "__main__":
    main()
