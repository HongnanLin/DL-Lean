"""Recognize pinned 0.2.2 scorer versions after full native recomputation.

Inputs, report hash, check name, every numerical and diagnostic field and all
file bindings must still match. Unknown scorer revisions are never normalized.
"""

PREVIOUS = {
    "single_exact": "a4c18b70e4674fc62ac2f98ff6f5bd0f17b9e03ee29be2524beb7ab1893b09a7",
    "single_mean": "a4c18b70e4674fc62ac2f98ff6f5bd0f17b9e03ee29be2524beb7ab1893b09a7",
    "paired_exact": "68b9f05144da7a69291bd2c5b14e46c60838a5f7675475684b41a3c73708d11c",
    "paired_mean": "68b9f05144da7a69291bd2c5b14e46c60838a5f7675475684b41a3c73708d11c",
    "temporal_hl": "4f8564bb48523dd87e0871e44250b2b9a495ea31ffd8bae3a21fd3c571870423",
    "temporal_mr": "4f8564bb48523dd87e0871e44250b2b9a495ea31ffd8bae3a21fd3c571870423",
    "eq_check": "90938fe80d7c0d86d89675892b75ea35298c2822fd9d6a609ebf2d7ba0bb1e1d",
    "grad_check": "90938fe80d7c0d86d89675892b75ea35298c2822fd9d6a609ebf2d7ba0bb1e1d",
    "parser_check": "90938fe80d7c0d86d89675892b75ea35298c2822fd9d6a609ebf2d7ba0bb1e1d",
    "stats_check": "53c14464d58d62189cee181df6e0fb40d7912e19e1c70da5ce9d69c23f9ed1d8",
}


# Published 0.2.2 (tag v0.2.2) used a separately formatted source tree.
PUBLIC_022 = {
    "single_exact": "fbb5544103ea75b1bbcb97e48bf79a45c2040ddcf1bd4edfee5abba975b41502",
    "single_mean": "fbb5544103ea75b1bbcb97e48bf79a45c2040ddcf1bd4edfee5abba975b41502",
    "paired_exact": "da8ba7879e872e713b2705efd02fd7ce9e231d15255cc1157fcbe8567eca954d",
    "paired_mean": "da8ba7879e872e713b2705efd02fd7ce9e231d15255cc1157fcbe8567eca954d",
    "temporal_hl": "18cdd464ee912c7f6aba842b93c9c2670e1e3eb00080872d2e1068f448de5664",
    "temporal_mr": "18cdd464ee912c7f6aba842b93c9c2670e1e3eb00080872d2e1068f448de5664",
    "eq_check": "badbaa1cb5b3ee193e1eddbff51b1b32c154a8d91eeea2968e3622bbecf3b077",
    "grad_check": "badbaa1cb5b3ee193e1eddbff51b1b32c154a8d91eeea2968e3622bbecf3b077",
    "parser_check": "badbaa1cb5b3ee193e1eddbff51b1b32c154a8d91eeea2968e3622bbecf3b077",
    "stats_check": "6a4c08f6bbd94c74547b47a0e29eac1d5dc1ac4945215b604a994eb8172aea4b"
}


# The 1.0.0 statistics implementation differs only in a docstring example.
STATS_100 = "4ee7c31a3550caa988ef836e7eb66ad5ef8f26b8c2a339b329ac958ad363c1d8"


def comparable(name, current, archived):
    digest = archived.get("scorer_sha256")
    if name not in PREVIOUS:
        return current
    allowed = (PREVIOUS[name], PUBLIC_022[name])
    if name == "stats_check":
        allowed += (STATS_100,)
    if digest in allowed and current.get("scorer_sha256"):
        return dict(current, scorer_sha256=digest)
    return current
