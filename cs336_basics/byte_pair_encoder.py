from .common import sanitize_special_tokens

class BytePairEncoder:
    def __init__(self, initial_vocab: dict[int, bytes], special_tokens: list[str]):
        self.vocabulary: dict[int, bytes] = initial_vocab.copy()
        self.merges : list[tuple[bytes, bytes]] = []
        self.next_token = len(initial_vocab)
        self.add_special_tokens_to_vocab(special_tokens)

    def add_special_tokens_to_vocab(self, special_tokens: list[str]):
        special_tokens = sanitize_special_tokens(special_tokens)
        for s in special_tokens:
            self.vocabulary[self.next_token] = s.encode("utf-8")
            self.next_token += 1

    def train(self, byte_tokens_freq: dict[tuple[int, ...], int], max_vocab_size: int) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
        """
        Takes input as byte tokens of text and corresponding freq
        """      
        while len(self.vocabulary) < max_vocab_size:
            most_freq_pair: tuple[int, int] = self.get_most_freq_pair(byte_tokens_freq)
            
            if most_freq_pair is None:
                break
            
            byte_tokens_freq = self.merge_pair(byte_tokens_freq, most_freq_pair)

        return self.vocabulary, self.merges

    def merge_pair(self, byte_tokens_freq: dict[tuple[int, ...], int], most_freq_pair: tuple[int, int]) -> dict[tuple[int, ...], int]:
        merged_byte_token_freq: dict[tuple[int, ...], int] = {}
        for k, f in byte_tokens_freq.items():
            merged_byte_tokens : list[int] = []
            i = 0
            while i < len(k) -1:
                pair = (k[i], k[i+1])
                if pair == most_freq_pair:
                    merged_byte_tokens.append(self.next_token)
                    i = i+2
                else:
                    merged_byte_tokens.append(k[i])
                    i = i+1

            # if we haven't reached end of list, then add the last token
            if i == len(k) - 1:
                merged_byte_tokens.append(k[i])

            key: tuple[int, ...] = tuple(merged_byte_tokens)
            merged_byte_token_freq[key] = merged_byte_token_freq.get(key,0) + f

        self.merges.append((self.vocabulary[most_freq_pair[0]], self.vocabulary[most_freq_pair[1]]))
        self.vocabulary[self.next_token] =  self.vocabulary[most_freq_pair[0]] + self.vocabulary[most_freq_pair[1]]
        self.next_token = self.next_token + 1
        return merged_byte_token_freq

    def count_pairs(self, byte_tokens_freq: dict[tuple[int, ...], int]) -> dict[tuple[int, int], int]:
        pair_freq: dict[tuple[int, int], int] = {}
        
        for k, f in byte_tokens_freq.items():
            if len(k) == 1:
                continue

            for i in range(len(k) - 1):
                pair = (k[i], k[i+1])
                pair_freq[pair] = pair_freq.get(pair, 0) + f

        return pair_freq

    def get_most_freq_pair(self, byte_tokens_freq: dict[tuple[int, ...], int]) -> tuple[int, int] | None:
        pair_freq: dict[tuple[int, int], int] = self.count_pairs(byte_tokens_freq)
        if not pair_freq:
            return None
        return max(pair_freq, key= lambda k: (pair_freq[k], (self.vocabulary[k[0]], self.vocabulary[k[1]])) )


