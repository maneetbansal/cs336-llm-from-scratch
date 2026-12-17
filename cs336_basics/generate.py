import argparse

import torch
from tokenizers import Tokenizer

from cs336_basics.decoding import generate
from cs336_basics.transformer_lm import TransformerLM


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--device", default="cpu")

    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=384)
    parser.add_argument("--rope-theta", type=float, default=10000)

    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)

    return parser.parse_args()


def main():
    args = parse_args()

    tokenizer = Tokenizer.from_file(args.tokenizer)

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        theta=args.rope_theta,
        device=args.device,
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=args.device,
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    eos_token_id = tokenizer.token_to_id("<|endoftext|>")

    input_ids = torch.tensor(
        [tokenizer.encode(args.prompt).ids],
        dtype=torch.long,
        device=args.device,
    )

    output_ids = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=eos_token_id,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    text = tokenizer.decode(output_ids[0].tolist())

    print(f"Prompt: {args.prompt}")
    print(f"Temperature: {args.temperature}")
    print(f"Top-p: {args.top_p}")
    print(f"\nGenerated text:\n{text}")


if __name__ == "__main__":
    main()
