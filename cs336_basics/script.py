from .tokenizer import Tokenizer
from .byte_pair_encoder import BytePairEncoder
from .common import pre_tokenize

MAX_VOCAB_SIZE: int = 300

def get_vocabulary() -> dict[int, bytes] :
    """
    Returns initial volcabulary. 
    The return type is mapping from tokenId to byte representation of the token
    of a token
    """

    # for now let's only get the vocabulary for english characters
    vocab: dict[int, bytes] = {}

    for i in range(0, 256):
        vocab[i] = bytes([i])

    return vocab

training_text = (
    "hello hello hello hello "
    "world world world "
    "hello world hello world "
    "café café café "
    "こんにちは こんにちは "
    "<|endoftext|>"
    "hello again!"
)

special_tokens = ["<|endoftext|>"]

# byte_tokens_freq: dict[tuple[int, ...], int] = pre_tokenize("low low low low low lower lower widest widest widest newest newest newest newest newest newest")

byte_tokens_freq: dict[tuple[int, ...], int] = pre_tokenize(training_text, special_tokens)

initial_vocab = get_vocabulary()

bpe: BytePairEncoder =  BytePairEncoder(initial_vocab, special_tokens)
trained_vocab, merges = bpe.train(byte_tokens_freq, MAX_VOCAB_SIZE)

tokenizer = Tokenizer(trained_vocab, special_tokens, merges)

text = "hello world<|endoftext|>こんにちは café!"

ids = tokenizer.encode(text)
decoded = tokenizer.decode(ids)

print("Original:", text)
print("Token IDs:", ids)
print("Decoded: ", decoded)

assert decoded == text



