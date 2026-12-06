"""Candidate changes, written as exact text edits of ivt_tracker.py.

Nothing here touches the project file. common.load_tracker(keys) applies the edits to
the file's text in memory, so a tested change is exactly the diff that would be made.
Each edit's old text must occur exactly once. One letter per candidate; combine letters.
"""

SWITCH = '    settings = config.recovery\n    tracker.mode = "recovery"\n'


def purge(frames: int) -> list[tuple[str, str]]:
    """Plan step 2: at the switch into matching, drop the recent (non-permanent)
    checkpoints saved in the last `frames` frames, because the box was already
    shrinking when they were saved."""
    return [(
        SWITCH,
        '    settings = config.recovery\n'
        '    if tracker.mode == "tracking":  # just switched: forget checkpoints saved during the shrink\n'
        f'        tracker.memory = [s for s in tracker.memory if s.is_anchor or s.frame_index <= frame_index - {frames}]\n'
        '    tracker.mode = "recovery"\n',
    )]


# Plan step 5 candidate: in matching mode, RANK candidates by normalised correlation with each
# checkpoint's mean image instead of by the Gaussian PCA fit. The confidence used for the
# accept threshold is unchanged (still the PCA fit of the checkpoint that correlates best).
# The score is correlation x number of pixels, so the existing margin test
# (score gap / number of pixels >= match_margin) becomes a gap in correlation.
CORRELATION = [
    ("def match_appearance_memory(",
     "def correlation(samples: FloatArray, template: FloatArray) -> FloatArray:\n"
     "    \"\"\"Normalised cross-correlation of each patch column with one template; ignores brightness and contrast.\"\"\"\n"
     "    centred = samples - samples.mean(axis=0)\n"
     "    reference = template - template.mean()\n"
     "    norms = np.linalg.norm(centred, axis=0) * np.linalg.norm(reference)\n"
     "    return (reference @ centred) / np.maximum(norms, 1e-12)\n"
     "\n\n"
     "def match_appearance_memory("),
    ("        model_scores, error = gaussian_memory_log_likelihood(samples, snapshot.appearance, config)\n"
     "        model_scores += np.log(prior)\n",
     "        _, error = gaussian_memory_log_likelihood(samples, snapshot.appearance, config)\n"
     "        model_scores = samples.shape[0] * correlation(samples, snapshot.appearance.mean) + np.log(prior)\n"),
]

# The same idea with nothing else disturbed: the confidence and the matched checkpoint are
# computed exactly as now (best PCA fit); only the score used to RANK candidates and for the
# margin test becomes the best correlation with any checkpoint's mean image. Tracking mode
# ignores that score, so runs are identical to the baseline until the first switch.
RANKING_ONLY = [
    CORRELATION[0],
    ("    scores = np.full(count, -np.inf)\n    confidence = np.zeros(count)\n",
     "    scores = np.full(count, -np.inf)\n    ranking = np.full(count, -np.inf)\n    confidence = np.zeros(count)\n"),
    ("        checkpoint_ids[better] = snapshot.checkpoint_id\n    return scores, confidence, checkpoint_ids\n",
     "        checkpoint_ids[better] = snapshot.checkpoint_id\n"
     "        ranking[supported] = np.maximum(ranking, samples.shape[0] * correlation(samples, snapshot.appearance.mean))[supported]\n"
     "    return ranking, confidence, checkpoint_ids\n"),
]

FIXES = {
    "p": purge(25),   # the shrink before a switch lasted about 25 frames in the baseline
    "q": purge(50),   # a wider window, to see whether more forgetting helps or hurts
    "c": CORRELATION,
    "d": RANKING_ONLY,
}


def apply(source: str, keys: str) -> str:
    for key in keys:
        for old, new in FIXES[key]:
            assert source.count(old) == 1, (key, old[:60], source.count(old))
            source = source.replace(old, new)
    return source
