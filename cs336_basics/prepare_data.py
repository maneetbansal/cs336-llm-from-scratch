import argparse
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

EOS_TOKEN = "<|endoftext|>"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=10_000)

    return parser.parse_args()


def train_tokenizer(
    train_path: Path,
    vocab_size: int,
) -> Tokenizer:

    tokenizer = Tokenizer(BPE())

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False,
    )

    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS_TOKEN],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train(
        files=[str(train_path)],
        trainer=trainer,
    )

    return tokenizer


def encode_dataset(
    tokenizer: Tokenizer,
    input_path: Path,
    output_path: Path,
):
    start = time.perf_counter()

    def documents():
        # Read complete documents instead of arbitrary chunks.
        buffer = ""

        with input_path.open("r", encoding="utf-8") as f:
            for line in f:
                buffer += line

                while EOS_TOKEN in buffer:
                    document, buffer = buffer.split(EOS_TOKEN, maxsplit=1)

                    yield document + EOS_TOKEN

            if buffer:
                yield buffer

    def token_iterator():
        for document in documents():
            yield from tokenizer.encode(document).ids

    # Avoid constructing a large Python list of token IDs.
    tokens = np.fromiter(
        token_iterator(),
        dtype=np.uint16,
    )

    np.save(output_path, tokens)

    elapsed = time.perf_counter() - start

    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Total tokens: {len(tokens):,}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Throughput: {len(tokens) / elapsed:,.0f} tokens/s")
    print(f"Min token ID: {tokens.min()}")
    print(f"Max token ID: {tokens.max()}")
    print(f"Array size: {tokens.nbytes / 1024**2:.2f} MiB")
    print()


def main():
    args = parse_args()

    if not 257 <= args.vocab_size <= 65_536:
        raise ValueError("Vocabulary size must be in [257, 65536]")

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    start = time.perf_counter()

    print("Training tokenizer...")

    tokenizer = train_tokenizer(
        args.train_data,
        args.vocab_size,
    )

    tokenizer.save(str(args.output_dir / "tokenizer.json"))

    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"EOS token ID: {tokenizer.token_to_id(EOS_TOKEN)}")
    print(f"Training time: {time.perf_counter() - start:.2f}s")

    # Sanity check.
    text = "Once upon a time, there was a little girl."

    encoded = tokenizer.encode(text).ids
    decoded = tokenizer.decode(encoded)

    assert decoded == text

    print(f"Original: {text}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")

    print("\nEncoding training dataset...")

    encode_dataset(
        tokenizer,
        args.train_data,
        args.output_dir / "train.npy",
    )

    print("Encoding validation dataset...")

    encode_dataset(
        tokenizer,
        args.val_data,
        args.output_dir / "val.npy",
    )


if __name__ == "__main__":
    main()
