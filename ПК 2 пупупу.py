import nltk
from nltk.corpus import gutenberg
from nltk import FreqDist


def download_resources():
    nltk.download("gutenberg")
    nltk.download("averaged_perceptron_tagger_eng")
    nltk.download("universal_tagset")


def analyze_text():
    words = gutenberg.words("austen-sense.txt")[:2000]
    tagged_words = nltk.pos_tag(words, tagset="universal")
    verbs = [
        word.lower()
        for word, tag in tagged_words
        if tag == "VERB"
    ]

    frequencies = FreqDist(verbs)
    return frequencies, len(words), len(verbs)


def show_results(frequencies, total_words, verb_count):
    print(f"Глаголов в первых {total_words} словах: {verb_count}")
    print("10 самых частых глаголов:")

    for word, count in frequencies.most_common(10):
        print(f"{word} — {count}")


def main():
    """Запускает программу."""
    download_resources()
    frequencies, total_words, verb_count = analyze_text()
    show_results(frequencies, total_words, verb_count)


if __name__ == "__main__":
    main()
