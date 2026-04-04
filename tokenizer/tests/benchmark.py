import sys
import os
import time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from normalizer import Normalizer
from pretokenizer import PreTokenizer
from unigram import train, viterbi_segment
from trainer import UnigramTrainer

sentences_en = [
    "hello world this is a test sentence",
    "the quick brown fox jumps over the lazy dog",
    "machine learning is a subset of artificial intelligence",
    "natural language processing helps computers understand text",
    "deep learning models require large amounts of training data",
]

sentences_vi = [
    "xin chào thế giới đây là câu thử nghiệm",
    "học máy là một nhánh của trí tuệ nhân tạo",
    "xử lý ngôn ngữ tự nhiên giúp máy tính hiểu văn bản",
    "mô hình học sâu cần nhiều dữ liệu huấn luyện",
    "việt nam là một đất nước đẹp",
]

corpus = (sentences_en + sentences_vi) * 1000
print(f"Corpus size: {len(corpus)} sentences")

norm = Normalizer()
pre = PreTokenizer()

from collections import Counter
word_freqs = Counter()
for sent in corpus:
    sent = norm.normalize(sent)
    words = pre.pre_tokenize(sent)
    word_freqs.update(words)

print(f"Unique words: {len(word_freqs)}")
print(f"Total tokens: {sum(word_freqs.values())}")

# Train vocab
vocab = train(dict(word_freqs), vocab_size=500)
print(f"\nVocab size: {len(vocab)}")
print("================================================")
test_sentences = corpus[:1000]  

# Benchmark
print("\nBenchmarking encode speed...")
start = time.time()

total_tokens = 0
for sent in test_sentences:
    sent = norm.normalize(sent)
    words = pre.pre_tokenize(sent)
    for word in words:
        tokens, _ = viterbi_segment(word, vocab)
        total_tokens += len(tokens)

elapsed = time.time() - start

print(f"Sentences:     {len(test_sentences)}")
print(f"Total tokens:  {total_tokens}")
print(f"Time:          {elapsed:.4f}s")
print(f"Speed:         {len(test_sentences) / elapsed:.0f} sentences/sec")
print(f"Token speed:   {total_tokens / elapsed:.0f} tokens/sec")

print("===================================")
from sampler import sample_segment

print("\nBenchmarking sampler speed...")
start = time.time()

total_tokens = 0
for sent in test_sentences:
    sent = norm.normalize(sent)
    words = pre.pre_tokenize(sent)
    for word in words:
        tokens = sample_segment(word, vocab, alpha=0.1)
        total_tokens += len(tokens)

elapsed = time.time() - start

print(f"Sentences:     {len(test_sentences)}")
print(f"Total tokens:  {total_tokens}")
print(f"Time:          {elapsed:.4f}s")
print(f"Speed:         {len(test_sentences) / elapsed:.0f} sentences/sec")
print(f"Token speed:   {total_tokens / elapsed:.0f} tokens/sec")