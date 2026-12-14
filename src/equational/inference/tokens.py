"""Token counting with the declared model encoding."""
import tiktoken
from functools import lru_cache


@lru_cache(maxsize=8)
def encoding(name):
    return tiktoken.get_encoding(name)


def count_tokens(text, name="o200k_base"):
    return len(encoding(name).encode(text, disallowed_special=()))


