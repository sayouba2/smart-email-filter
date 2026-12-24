"""Train Word2Vec CBOW with negative sampling on tokenized e-mails."""

import math

import numpy as np
from numba import njit


@njit
def _train_cbow(tokens, boundaries, keep_probabilities, negative_cdf, vector_size, window, negative, epochs, seed):
    np.random.seed(seed)
    vocabulary_size = len(negative_cdf)
    inputs = ((np.random.random((vocabulary_size, vector_size)) - 0.5) / vector_size).astype(np.float32)
    outputs = np.zeros((vocabulary_size, vector_size), dtype=np.float32)
    retained = np.empty(np.diff(boundaries).max(), dtype=np.int32)
    context_mean = np.empty(vector_size, dtype=np.float32)
    context_gradient = np.empty(vector_size, dtype=np.float32)
    total_steps = epochs * len(tokens)

    for epoch in range(epochs):
        for document in range(len(boundaries) - 1):
            start, stop = boundaries[document], boundaries[document + 1]
            retained_count = 0
            for token in tokens[start:stop]:
                if np.random.random() < keep_probabilities[token]:
                    retained[retained_count] = token
                    retained_count += 1

            for position in range(retained_count):
                radius = np.random.randint(1, window + 1)
                left = max(0, position - radius)
                right = min(retained_count, position + radius + 1)
                context_count = right - left - 1
                if context_count == 0:
                    continue

                target = retained[position]
                context_mean[:] = 0.0
                context_gradient[:] = 0.0
                for context_position in range(left, right):
                    if context_position == position:
                        continue
                    context_token = retained[context_position]
                    for dimension in range(vector_size):
                        context_mean[dimension] += inputs[context_token, dimension]
                context_mean /= np.float32(context_count)

                consumed = epoch * len(tokens) + start + position * (stop - start) / retained_count
                progress = consumed / total_steps
                learning_rate = 0.025 * (1.0 - progress) + 0.0001 * progress

                # The center word is positive. Draw negatives from the smoothed unigram distribution.
                for example in range(negative + 1):
                    output_token = target
                    label = 1.0
                    if example > 0:
                        label = 0.0
                        while output_token == target:
                            draw = np.random.random()
                            output_token = np.searchsorted(negative_cdf, draw, side="right")

                    score = 0.0
                    for dimension in range(vector_size):
                        score += context_mean[dimension] * outputs[output_token, dimension]
                    if score >= 0.0:
                        probability = 1.0 / (1.0 + math.exp(-score))
                    else:
                        exponent = math.exp(score)
                        probability = exponent / (1.0 + exponent)
                    step = np.float32(learning_rate * (label - probability))

                    for dimension in range(vector_size):
                        context_gradient[dimension] += step * outputs[output_token, dimension]
                        outputs[output_token, dimension] += step * context_mean[dimension]

                # Every input word receives its share of the gradient of the context mean.
                context_gradient /= np.float32(context_count)
                for context_position in range(left, right):
                    if context_position == position:
                        continue
                    context_token = retained[context_position]
                    for dimension in range(vector_size):
                        inputs[context_token, dimension] += context_gradient[dimension]

    return inputs


def fit_word2vec(
    train_tokens: list[np.ndarray],
    vocabulary_size: int,
    *,
    vector_size: int = 64,
    window: int = 5,
    negative: int = 5,
    epochs: int = 5,
    seed: int = 42,
    sample: float = 1e-3,
) -> np.ndarray:
    """Return float32 input embeddings in vocabulary order, learned from train only.

    Each array contains the in-vocabulary token IDs of one e-mail. Frequent-word
    subsampling follows Word2Vec's keep probabilities. Set sample to zero to disable it.
    """
    if min(vocabulary_size, vector_size, window, negative, epochs) < 1 or sample < 0.0:
        raise ValueError("Word2Vec dimensions, window, negatives and epochs must be positive, and sample nonnegative.")
    if any(token_ids.ndim != 1 for token_ids in train_tokens):
        raise ValueError("Each e-mail must contain a one-dimensional array of token IDs.")
    lengths = np.asarray([len(token_ids) for token_ids in train_tokens], dtype=np.int64)
    if len(lengths) == 0 or lengths.max() < 2:
        raise ValueError("At least one e-mail must contain two tokens to form a context.")

    flattened = np.concatenate(train_tokens)
    if not np.issubdtype(flattened.dtype, np.integer) or flattened.min() < 0 or flattened.max() >= vocabulary_size:
        raise ValueError("Token IDs must be integers within the vocabulary.")
    tokens = flattened.astype(np.int32, copy=False)
    boundaries = np.concatenate(([0], np.cumsum(lengths)))

    counts = np.bincount(tokens, minlength=vocabulary_size).astype(np.float64)
    present = counts > 0
    if present.sum() < 2:
        raise ValueError("At least two observed words are needed for negative sampling.")

    keep_probabilities = np.ones(vocabulary_size, dtype=np.float64)
    if sample > 0.0:
        frequency = counts[present] / len(tokens)
        keep_probabilities[present] = np.minimum(1.0, (np.sqrt(frequency / sample) + 1.0) * sample / frequency)

    negative_cdf = np.cumsum(counts**0.75)
    negative_cdf /= negative_cdf[-1]
    return _train_cbow(
        tokens, boundaries, keep_probabilities, negative_cdf, vector_size, window, negative, epochs, seed
    )
