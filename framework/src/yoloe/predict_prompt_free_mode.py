#!/usr/bin/env python3
import argparse

from ultralytics import YOLOE


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLOE prompt-free inference.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--base-model", required=True, help="Base unfused model yaml or checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Prompt-free checkpoint")
    parser.add_argument("--vocab-file", required=True, help="Text file with one class/tag per line")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--max-det", type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.vocab_file, "r", encoding="utf-8") as f:
        names = [x.strip() for x in f.readlines() if x.strip()]

    unfused_model = YOLOE(args.base_model)
    if args.base_model.endswith(".yaml"):
        unfused_model.load(args.checkpoint.replace("-pf.pt", ".pt"))
    unfused_model.eval()
    unfused_model.to(args.device)
    vocab = unfused_model.get_vocab(names)

    model = YOLOE(args.checkpoint).to(args.device)
    model.set_vocab(vocab, names=names)
    model.model.model[-1].is_fused = True
    model.model.model[-1].conf = args.conf
    model.model.model[-1].max_det = args.max_det
    model.predict(args.source, save=True)


if __name__ == "__main__":
    main()
