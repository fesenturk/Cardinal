"""Validate generated UTF-8 incrementally and prevent short repeating token cycles."""

import codecs
import torch


def cycle(history, token):
    end = history[-35:] + [token]
    for n in range(1, min(12, len(end) // 3) + 1):
        if end[-n:] == end[-2 * n : -n] == end[-3 * n : -2 * n]:
            return True
    return False


def choose(logits, temperature, top_p, rng):
    if temperature <= 0:
        return int(logits.argmax())
    p = (logits / temperature).softmax(-1)
    values, order = p.sort(descending=True)
    values.masked_fill_(values.cumsum(0) - values >= top_p, 0)
    return int(order[torch.multinomial(values, 1, generator=rng)])


def safe_next(
    logits, tokenizer, history, decoder, remaining, temperature, top_p, rng, stats
):
    state = decoder.getstate()
    scores = logits
    while True:
        candidate = choose(scores, temperature, top_p, rng)
        reason = None
        if candidate == 1:
            if state[0]:
                reason = "utf8_redirections"
        elif not 6 <= candidate < tokenizer.size:
            reason = "control_redirections"
        elif cycle(history, candidate):
            reason = "cycle_redirections"
        else:
            probe = codecs.getincrementaldecoder("utf-8")("strict")
            probe.setstate(state)
            try:
                probe.decode(tokenizer.bytes(candidate), final=remaining == 1)
            except UnicodeDecodeError:
                reason = "utf8_redirections"
        if reason is None:
            return candidate
        if scores is logits:
            scores = logits.clone()
        scores[candidate] = -torch.inf
        stats[reason] = stats.get(reason, 0) + 1
