import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def pre_tokenize(text: str, special_tokens: list[str]) -> dict[tuple[int, ...], int]:
    """
    Method to tokenize the give text as per GPT-2 Style Regex. 
    It converts each token to numeric bytes reperesnting their utf-8 encode.
    It returns the frequency of each token
    """
    byte_tokens_freq: dict[tuple[int, ...], int] = {}
    subtext: list[str] = split_by_special_tokens(text, special_tokens)
    for s in subtext:
        itr = re.finditer(PAT, s)
        for next_token in itr:
            next_token_bytes = tuple(next_token.group().encode("utf-8"))
            byte_tokens_freq[next_token_bytes] = byte_tokens_freq.get(next_token_bytes, 0) + 1
    return byte_tokens_freq

def split_by_special_tokens(text: str, special_tokens: list[str], keep_special_tokens: bool = False) -> list[str]:
    special_tokens = sanitize_special_tokens(special_tokens)
    
    if not special_tokens:
        return [text]
    
    # Prioritize the longer tokens in case of overlappign tokens
    escaped = [re.escape(token) for token in special_tokens]
    pattern = "|".join(escaped)
    if keep_special_tokens:
        pattern = f"({pattern})"
    return re.split(pattern, text)

def sanitize_special_tokens(special_tokens: list[str]) -> list[str]:
    """
    Remove duplicates and empty tokens.
    Sort by descending length, then lexicographically.
    """
    return sorted(
        {token for token in special_tokens if token},
        key=lambda token: (-len(token), token)
    )

