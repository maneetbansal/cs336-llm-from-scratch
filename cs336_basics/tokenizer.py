
import regex as re
from .common import PAT, split_by_special_tokens
from collections.abc import Iterable, Iterator

class Tokenizer:
    """
    Given raw string, returns tokens. 
    """

    def __init__(self, vocab: dict[int, bytes], special_tokens: list[str], merges: list[tuple[bytes, bytes]]):
        self.vocab = vocab
        self.special_tokens = special_tokens
        self.merges = merges

        # Token bytes -> token ID
        self.reverse_vocab = {
            token_bytes: token_id
            for token_id, token_bytes in vocab.items()
        }

        # Dictionary 2: merge pair -> priority
        # Smaller rank means higher priority.
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: rank
            for rank, pair in enumerate(merges)
        }

    def encode(self, text:str) -> list[int]:
        ret: list[int] = []
        subtext: list[str] = split_by_special_tokens(text, self.special_tokens, True)

        for s in subtext:
            if s in self.special_tokens:
                ret.append(self.reverse_vocab[s.encode("utf-8")])
            else:
                itr = re.finditer(PAT, s)
                for next_token in itr:
                    next_token_bytes = [
                        bytes([b])
                        for b in next_token.group().encode("utf-8")
                    ]
                    merged_bytes = self.apply_merges(next_token_bytes)
                    for mb in merged_bytes:
                        ret.append(self.reverse_vocab[mb])
        return ret

    def encode_iterable(
        self,
        iterable: Iterable[str]
    ) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, tokens: list[int]) -> str:
        ret = b"".join(self.vocab[t] for t in tokens)
        return ret.decode("utf-8", errors="replace")

    def apply_merges(self, byte_tokens: list[bytes]) -> list[bytes]:
        
        while len(byte_tokens) > 1:

            best_pair: tuple[bytes, bytes] | None = None
            best_rank = float("inf")

            # Step 1: Find the highest-priority adjacent pair.
            for i in range(len(byte_tokens) - 1):
                pair = (
                    byte_tokens[i],
                    byte_tokens[i + 1],
                )

                rank = self.merge_ranks.get(pair)

                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            # Step 2: No learned merge is applicable.
            if best_pair is None:
                break

            # Step 3: Merge all non-overlapping occurrences
            # of the selected pair, left to right.
            new_byte_tokens: list[bytes] = []
            i = 0

            while i < len(byte_tokens):
                if (
                    i + 1 < len(byte_tokens)
                    and (byte_tokens[i], byte_tokens[i + 1])
                    == best_pair
                ):
                    new_byte_tokens.append(
                        byte_tokens[i] + byte_tokens[i + 1]
                    )
                    i += 2
                else:
                    new_byte_tokens.append(byte_tokens[i])
                    i += 1

            byte_tokens = new_byte_tokens

        return byte_tokens


    