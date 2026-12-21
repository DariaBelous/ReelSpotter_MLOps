from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

SEED = 42
INTENTS = ("POSITIVE", "NEGATIVE", "NEW_PLACE", "NEW_ANGLE",
           "PHOTO_OFFER", "HINT", "HYPOTHESIS")
LABELS = INTENTS + ("OTHER",)


def mark_start(text):
    # «нет, это...» и «там нет...» дают разные пары слов.
    return "__start__ " + text.lower().replace("ё", "е")


def baseline():
    clf = LogisticRegression(solver="liblinear", class_weight="balanced", random_state=SEED)
    return make_pipeline(TfidfVectorizer(), OneVsRestClassifier(clf))


def candidate(*, C=1.0, word_min_df=1, char_min_df=1, word_range=(1, 2)):
    words = TfidfVectorizer(
        preprocessor=mark_start, token_pattern=r"(?u)\b\w+\b|\?",
        ngram_range=word_range, min_df=word_min_df, binary=True, use_idf=False,
    )
    chars = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), min_df=char_min_df, use_idf=False,
    )
    clf = LinearSVC(C=C, class_weight="balanced", dual=True, random_state=SEED)
    return make_pipeline(make_union(words, chars), OneVsRestClassifier(clf))


def decode(scores, threshold):
    found = [label for label, score in zip(INTENTS, scores) if score > threshold]
    return found or ["OTHER"]


def predict(model, text):
    if not isinstance(text, str) or not text.strip():
        return None
    scores = model["pipeline"].decision_function([text.strip()])[0]
    return decode(scores, model["threshold"])
